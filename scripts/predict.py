#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from motion_understanding.data import load_pose_depth_tensors
from motion_understanding.data.datasets.pose_image_dataset import validate_background_filename
from motion_understanding.data.transforms import build_image_transform
from motion_understanding.evaluation import load_student_model_from_checkpoint
from motion_understanding.inference import StudentVisionTower, swap_vlm_vision_tower
from motion_understanding.inference.vlm_hosts import build_vlm_host
from motion_understanding.models import PoseImageEncoderConfig
from motion_understanding.utils import load_experiment_config, load_rgb_image
from motion_understanding.utils.config import _load_yaml
from train import build_model_config


DEFAULT_CAPTION_PROMPT = (
    "Write one concise sentence describing only the person's visible action. "
    "No reasoning, no bullet points, no extra commentary."
)
DEFAULT_VIDEO_CAPTION_PROMPT = "Describe the person's action across these frames in one short sentence."


class MinimalHost(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = torch.nn.Identity()


class VideoFrameSelection:
    def __init__(self, *, frame_path: Path, frame_index: int | None) -> None:
        self.frame_path = frame_path
        self.frame_index = frame_index

    @property
    def frame_dir(self) -> Path:
        return self.frame_path.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run student embedding prediction or VLM caption prediction")
    parser.add_argument("--config", type=str, default="configs/experiment/pose_image_distillation_v1.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--scene-image", type=str, default=None)
    parser.add_argument("--pose-npz", type=str, default=None)
    parser.add_argument("--depth-npz", type=str, default=None)
    parser.add_argument("--depth-max-meters", type=float, default=10.0)
    parser.add_argument("--person-index", type=int, default=0)
    parser.add_argument("--pose-key", type=str, default="mhr_model_params")
    parser.add_argument("--predict-mode", choices=("embedding", "caption", "video-caption"), default="embedding")
    parser.add_argument("--vlm-config", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--host-image", type=str, default=None)
    parser.add_argument("--caption-mode", choices=("student_swap", "native"), default="student_swap")
    parser.add_argument("--frames-dir", type=str, default=None)
    parser.add_argument("--frame-glob", type=str, default="*/frame.jpg")
    parser.add_argument("--background-filename", type=str, default=None)
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--eval-device",
        type=str,
        default=None,
        help="Device for student and input tensors; defaults to auto.",
    )
    parser.add_argument(
        "--vlm-device",
        type=str,
        default=None,
        help="Device/device_map override for the VLM host config; defaults to the VLM YAML setting.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Deprecated alias for --eval-device only; does not override the VLM YAML device.",
    )
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    _validate_predict_args(args)
    return args


def main() -> None:
    args = parse_args()
    experiment = load_experiment_config(args.config)
    if args.predict_mode == "video-caption":
        payload = run_video_caption_prediction(experiment=experiment, args=args)
        emit_result(payload=payload, output_path=args.output)
        return
    if args.predict_mode == "caption" and args.caption_mode == "native":
        payload = run_native_caption_prediction(experiment=experiment, args=args)
        emit_result(payload=payload, output_path=args.output)
        return
    eval_device = resolve_eval_device(args)
    student = load_student_from_experiment(experiment=experiment, checkpoint_path=args.checkpoint, eval_device=eval_device)
    prepared = prepare_prediction_inputs(student=student, args=args, eval_device=eval_device)
    if args.predict_mode == "embedding":
        payload = run_embedding_prediction(student=student, prepared=prepared)
    else:
        payload = run_caption_prediction(experiment=experiment, student=student, prepared=prepared, args=args, eval_device=eval_device)
    emit_result(payload=payload, output_path=args.output)


def resolve_eval_device(args: argparse.Namespace) -> torch.device:
    requested_device = _resolve_eval_device_request(args)
    normalized = "auto" if requested_device is None else str(requested_device).strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA was requested for prediction but is unavailable: {requested_device}")
        return torch.device(normalized)
    return torch.device(normalized)


def apply_vlm_device_override(vlm_config: dict[str, Any], args: argparse.Namespace) -> None:
    vlm_device = getattr(args, "vlm_device", None)
    if vlm_device is not None:
        vlm_config["device"] = vlm_device


def load_student_from_experiment(
    *,
    experiment: dict[str, Any],
    checkpoint_path: str | None,
    eval_device: torch.device,
) -> torch.nn.Module:
    model_config: PoseImageEncoderConfig = build_model_config(experiment["model"])
    student = load_student_model_from_checkpoint(model_config=model_config, checkpoint_path=checkpoint_path)
    student.to(eval_device)
    student.eval()
    return student


def prepare_prediction_inputs(
    *,
    student: torch.nn.Module,
    args: argparse.Namespace,
    eval_device: torch.device,
) -> dict[str, Any]:
    transform = build_image_transform(student.image_encoder.input_image_size)
    scene_path = Path(args.scene_image).expanduser().resolve()
    pose_path = Path(args.pose_npz).expanduser().resolve()
    scene_tensor = transform(load_rgb_image(scene_path)).unsqueeze(0).to(eval_device)
    with np.load(pose_path, allow_pickle=False) as pose_npz:
        pose = torch.from_numpy(np.asarray(pose_npz[args.pose_key][args.person_index], dtype=np.float32).reshape(1, -1)).to(eval_device)
    pose_depth_image = None
    depth_path = None
    if getattr(student, "requires_pose_depth", False):
        if args.depth_npz is None:
            raise ValueError("The selected student model requires --depth-npz")
        depth_path = Path(args.depth_npz).expanduser().resolve()
        depth_image_size = int(getattr(student.pose_depth_encoder, "input_image_size", student.image_encoder.input_image_size))
        pose_depth_image = load_pose_depth_tensors(
            depth_path,
            image_size=depth_image_size,
            depth_max_meters=args.depth_max_meters,
        )["pose_depth_image"].unsqueeze(0).to(eval_device)
    elif args.depth_npz is not None:
        depth_path = Path(args.depth_npz).expanduser().resolve()
    return {
        "scene_path": scene_path,
        "scene_tensor": scene_tensor,
        "pose_path": pose_path,
        "pose": pose,
        "depth_path": depth_path,
        "pose_depth_image": pose_depth_image,
    }


def run_embedding_prediction(*, student: torch.nn.Module, prepared: dict[str, Any]) -> dict[str, Any]:
    host = MinimalHost()
    swap_vlm_vision_tower(host, student)
    with torch.no_grad():
        outputs = host.vision_model(
            pixel_values=prepared["scene_tensor"],
            pose=prepared["pose"],
            pose_depth_image=prepared["pose_depth_image"],
        )
    return {
        "predict_mode": "embedding",
        "last_hidden_state_shape": list(outputs.last_hidden_state.shape),
        "pooler_output_shape": list(outputs.pooler_output.shape),
    }


def run_caption_prediction(
    *,
    experiment: dict[str, Any],
    student: torch.nn.Module,
    prepared: dict[str, Any],
    args: argparse.Namespace,
    eval_device: torch.device,
) -> dict[str, Any]:
    caption_defaults = dict(experiment.get("caption_eval", {}))
    vlm_config_path = _resolve_vlm_config_path(args=args, caption_defaults=caption_defaults)
    vlm_config = _load_yaml(vlm_config_path)
    apply_vlm_device_override(vlm_config, args)
    host = build_vlm_host(vlm_config)
    prompt = str(args.prompt or caption_defaults.get("prompt") or DEFAULT_CAPTION_PROMPT)
    host_image_path = Path(args.host_image).expanduser().resolve() if args.host_image else prepared["scene_path"]
    host_image = load_rgb_image(host_image_path)
    if args.caption_mode == "student_swap":
        bridge_inputs = {
            "scene_image": prepared["scene_tensor"],
            "pose": prepared["pose"],
        }
        if prepared["pose_depth_image"] is not None:
            bridge_inputs["pose_depth_image"] = prepared["pose_depth_image"]
        result = host.generate(
            prompt=prompt,
            image=host_image,
            mode="student_swap",
            bridge=StudentVisionTower(student),
            bridge_inputs=bridge_inputs,
        )
    else:
        result = host.generate(
            prompt=prompt,
            image=host_image,
            mode="native",
        )
    payload = {
        "predict_mode": "caption",
        "caption_mode": args.caption_mode,
        **result.asdict(),
        "prompt": prompt,
        "scene_image": str(prepared["scene_path"]),
        "host_image": str(host_image_path),
        "pose_npz": str(prepared["pose_path"]),
        "depth_npz": None if prepared["depth_path"] is None else str(prepared["depth_path"]),
        "person_index": int(args.person_index),
        "eval_device": str(eval_device),
        "vlm_device_config": vlm_config.get("device", "auto"),
    }
    return payload


def run_native_caption_prediction(*, experiment: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    caption_defaults = dict(experiment.get("caption_eval", {}))
    vlm_config_path = _resolve_vlm_config_path(args=args, caption_defaults=caption_defaults)
    vlm_config = _load_yaml(vlm_config_path)
    apply_vlm_device_override(vlm_config, args)
    host = build_vlm_host(vlm_config)
    prompt = str(args.prompt or caption_defaults.get("prompt") or DEFAULT_CAPTION_PROMPT)
    host_image_path = Path(args.host_image or args.scene_image).expanduser().resolve()
    host_image = load_rgb_image(host_image_path)
    result = host.generate(
        prompt=prompt,
        image=host_image,
        mode="native",
    )
    payload = {
        "predict_mode": "caption",
        "caption_mode": "native",
        **result.asdict(),
        "prompt": prompt,
        "scene_image": None if args.scene_image is None else str(Path(args.scene_image).expanduser().resolve()),
        "host_image": str(host_image_path),
        "pose_npz": None if args.pose_npz is None else str(Path(args.pose_npz).expanduser().resolve()),
        "depth_npz": None if args.depth_npz is None else str(Path(args.depth_npz).expanduser().resolve()),
        "person_index": int(args.person_index),
        "vlm_device_config": vlm_config.get("device", "auto"),
    }
    return payload


def run_video_caption_prediction(*, experiment: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.caption_mode == "native":
        return run_native_video_caption_prediction(experiment=experiment, args=args)
    if args.caption_mode == "student_swap":
        return run_student_swap_video_caption_prediction(experiment=experiment, args=args)
    raise ValueError(f"Unsupported video caption mode: {args.caption_mode!r}")


def run_native_video_caption_prediction(*, experiment: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    caption_defaults = dict(experiment.get("caption_eval", {}))
    vlm_config_path = _resolve_vlm_config_path(args=args, caption_defaults=caption_defaults)
    vlm_config = _load_yaml(vlm_config_path)
    apply_vlm_device_override(vlm_config, args)
    host = build_vlm_host(vlm_config)
    prompt = str(args.prompt or caption_defaults.get("prompt") or DEFAULT_VIDEO_CAPTION_PROMPT)
    selected_frames = collect_video_frame_selections(
        frames_dir=Path(args.frames_dir).expanduser().resolve(),
        frame_glob=args.frame_glob,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        frame_stride=args.frame_stride,
    )
    images = [load_rgb_image(selection.frame_path) for selection in selected_frames]
    result = host.generate_multi_image(prompt=prompt, images=images, mode="native")
    return {
        "predict_mode": "video-caption",
        "caption_mode": "native",
        **result.asdict(),
        "prompt": prompt,
        "frames_dir": str(Path(args.frames_dir).expanduser().resolve()),
        "frame_glob": args.frame_glob,
        "start_frame": args.start_frame,
        "max_frames": int(args.max_frames),
        "frame_stride": int(args.frame_stride),
        "frame_count": len(selected_frames),
        "frame_indices": [selection.frame_index for selection in selected_frames],
        "frame_paths": [str(selection.frame_path) for selection in selected_frames],
        "vlm_device_config": vlm_config.get("device", "auto"),
    }


def run_student_swap_video_caption_prediction(*, experiment: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    eval_device = resolve_eval_device(args)
    student = load_student_from_experiment(experiment=experiment, checkpoint_path=args.checkpoint, eval_device=eval_device)
    selected_frames = collect_video_frame_selections(
        frames_dir=Path(args.frames_dir).expanduser().resolve(),
        frame_glob=args.frame_glob,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        frame_stride=args.frame_stride,
    )
    prepared = prepare_video_student_inputs(
        student=student,
        selections=selected_frames,
        args=args,
        eval_device=eval_device,
        background_filename=resolve_video_background_filename(experiment=experiment, args=args),
    )
    caption_defaults = dict(experiment.get("caption_eval", {}))
    vlm_config_path = _resolve_vlm_config_path(args=args, caption_defaults=caption_defaults)
    vlm_config = _load_yaml(vlm_config_path)
    apply_vlm_device_override(vlm_config, args)
    host = build_vlm_host(vlm_config)
    prompt = str(args.prompt or caption_defaults.get("prompt") or DEFAULT_VIDEO_CAPTION_PROMPT)
    bridge_inputs = {
        "scene_image": prepared["scene_tensor"],
        "pose": prepared["pose"],
    }
    if prepared["pose_depth_image"] is not None:
        bridge_inputs["pose_depth_image"] = prepared["pose_depth_image"]
    result = host.generate_multi_image(
        prompt=prompt,
        images=prepared["placeholder_images"],
        mode="student_swap",
        bridge=StudentVisionTower(student),
        bridge_inputs=bridge_inputs,
    )
    return {
        "predict_mode": "video-caption",
        "caption_mode": "student_swap",
        **result.asdict(),
        "prompt": prompt,
        "frames_dir": str(Path(args.frames_dir).expanduser().resolve()),
        "frame_glob": args.frame_glob,
        "start_frame": args.start_frame,
        "max_frames": int(args.max_frames),
        "frame_stride": int(args.frame_stride),
        "frame_count": len(selected_frames),
        "frame_indices": [selection.frame_index for selection in selected_frames],
        "frame_paths": [str(selection.frame_path) for selection in selected_frames],
        "background_filename": prepared["background_filename"],
        "placeholder_image_paths": [str(path) for path in prepared["placeholder_image_paths"]],
        "pose_npz_paths": [str(path) for path in prepared["pose_paths"]],
        "depth_npz_paths": None if prepared["depth_paths"] is None else [str(path) for path in prepared["depth_paths"]],
        "person_index": int(args.person_index),
        "pose_key": args.pose_key,
        "eval_device": str(eval_device),
        "vlm_device_config": vlm_config.get("device", "auto"),
    }


def collect_video_frame_paths(
    *,
    frames_dir: Path,
    frame_glob: str,
    start_frame: int | None,
    max_frames: int,
    frame_stride: int,
) -> list[Path]:
    selected = collect_video_frame_selections(
        frames_dir=frames_dir,
        frame_glob=frame_glob,
        start_frame=start_frame,
        max_frames=max_frames,
        frame_stride=frame_stride,
    )
    return [selection.frame_path for selection in selected]


def collect_video_frame_selections(
    *,
    frames_dir: Path,
    frame_glob: str,
    start_frame: int | None,
    max_frames: int,
    frame_stride: int,
) -> list[VideoFrameSelection]:
    if max_frames < 1:
        raise ValueError("--max-frames must be >= 1")
    if frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    if not frames_dir.exists():
        raise ValueError(f"--frames-dir does not exist: {frames_dir}")
    if not frames_dir.is_dir():
        raise ValueError(f"--frames-dir must be a directory: {frames_dir}")

    candidates = [
        VideoFrameSelection(frame_path=path.resolve(), frame_index=_extract_frame_index(path))
        for path in frames_dir.glob(frame_glob)
        if path.is_file()
    ]
    if not candidates:
        raise ValueError(f"No frame images matched --frame-glob {frame_glob!r} under {frames_dir}")

    all_numeric = all(candidate.frame_index is not None for candidate in candidates)
    if all_numeric:
        candidates.sort(key=lambda candidate: int(candidate.frame_index))
    else:
        if start_frame is not None:
            raise ValueError("--start-frame requires numeric parent frame directories, e.g. frames/001197/frame.jpg")
        candidates.sort(key=lambda candidate: str(candidate.frame_path))

    if start_frame is not None:
        candidates = [candidate for candidate in candidates if candidate.frame_index is not None and candidate.frame_index >= start_frame]

    selected = candidates[::frame_stride][:max_frames]
    if not selected:
        raise ValueError("Video frame selection produced no frames")
    return selected


def prepare_video_student_inputs(
    *,
    student: torch.nn.Module,
    selections: list[VideoFrameSelection],
    args: argparse.Namespace,
    eval_device: torch.device,
    background_filename: str = "background.jpg",
) -> dict[str, Any]:
    transform = build_image_transform(student.image_encoder.input_image_size)
    background_filename = validate_background_filename(background_filename)
    scene_tensors: list[torch.Tensor] = []
    poses: list[torch.Tensor] = []
    pose_depth_images: list[torch.Tensor] = []
    placeholder_images: list[Image.Image] = []
    placeholder_image_paths: list[Path] = []
    pose_paths: list[Path] = []
    depth_paths: list[Path] | None = [] if getattr(student, "requires_pose_depth", False) else None
    depth_image_size = int(getattr(student.pose_depth_encoder, "input_image_size", student.image_encoder.input_image_size))

    for selection in selections:
        scene_path = _resolve_video_background_path(selection=selection, background_filename=background_filename)
        pose_path = _require_video_frame_file(selection.frame_dir / "mhr_pose.npz", "pose artifact")
        scene_image = load_rgb_image(scene_path)
        scene_tensors.append(transform(scene_image))
        placeholder_images.append(scene_image)
        placeholder_image_paths.append(scene_path)
        pose_paths.append(pose_path)
        with np.load(pose_path, allow_pickle=False) as pose_npz:
            try:
                pose_array = np.asarray(pose_npz[args.pose_key][args.person_index], dtype=np.float32).reshape(-1)
            except KeyError as exc:
                raise KeyError(f"Pose artifact {pose_path} is missing key {args.pose_key!r}") from exc
        poses.append(torch.from_numpy(pose_array))
        if depth_paths is None:
            continue
        depth_path = _require_video_frame_file(selection.frame_dir / "depth.npz", "depth artifact")
        depth_paths.append(depth_path)
        pose_depth_images.append(
            load_pose_depth_tensors(
                depth_path,
                image_size=depth_image_size,
                depth_max_meters=args.depth_max_meters,
            )["pose_depth_image"]
        )

    prepared: dict[str, Any] = {
        "scene_tensor": torch.stack(scene_tensors, dim=0).to(eval_device),
        "pose": torch.stack(poses, dim=0).to(eval_device),
        "pose_paths": pose_paths,
        "placeholder_images": placeholder_images,
        "placeholder_image_paths": placeholder_image_paths,
        "background_filename": background_filename,
        "depth_paths": depth_paths,
        "pose_depth_image": None,
    }
    if depth_paths is not None:
        prepared["pose_depth_image"] = torch.stack(pose_depth_images, dim=0).to(eval_device)
    return prepared


def emit_result(*, payload: dict[str, Any], output_path: str | None) -> None:
    serialized = json.dumps(payload, indent=2)
    print(serialized)
    if output_path is None:
        return
    resolved = Path(output_path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(serialized + "\n", encoding="utf-8")


def _resolve_eval_device_request(args: argparse.Namespace) -> str | None:
    eval_device = getattr(args, "eval_device", None)
    deprecated_device = getattr(args, "device", None)
    if eval_device is not None and deprecated_device is not None:
        raise ValueError("Use either --eval-device or deprecated --device, not both")
    return eval_device if eval_device is not None else deprecated_device


def _resolve_vlm_config_path(*, args: argparse.Namespace, caption_defaults: dict[str, Any]) -> Path:
    vlm_config_value = args.vlm_config or caption_defaults.get("vlm_config")
    if vlm_config_value is None:
        raise ValueError("Caption prediction requires --vlm-config or experiment['caption_eval']['vlm_config']")
    return Path(vlm_config_value).expanduser().resolve()


def resolve_video_background_filename(*, experiment: dict[str, Any], args: argparse.Namespace) -> str:
    cli_value = getattr(args, "background_filename", None)
    if cli_value is not None:
        return validate_background_filename(cli_value)
    data_config = experiment.get("data", {})
    if not isinstance(data_config, dict):
        data_config = {}
    return validate_background_filename(str(data_config.get("background_filename", "background.jpg")))


def _validate_predict_args(args: argparse.Namespace) -> None:
    if args.predict_mode == "video-caption":
        if args.frames_dir is None:
            raise ValueError("--frames-dir is required for --predict-mode video-caption")
        if args.caption_mode == "student_swap" and args.checkpoint is None:
            raise ValueError("--checkpoint is required for --predict-mode video-caption --caption-mode student_swap")
        return
    if args.predict_mode == "embedding":
        if args.scene_image is None:
            raise ValueError("--scene-image is required for --predict-mode embedding")
        if args.pose_npz is None:
            raise ValueError("--pose-npz is required for --predict-mode embedding")
        return
    if args.caption_mode == "student_swap":
        if args.scene_image is None:
            raise ValueError("--scene-image is required for caption --caption-mode student_swap")
        if args.pose_npz is None:
            raise ValueError("--pose-npz is required for caption --caption-mode student_swap")
        return
    if args.host_image is None and args.scene_image is None:
        raise ValueError("caption --caption-mode native requires --host-image or --scene-image")


def _require_video_frame_file(path: Path, description: str) -> Path:
    expanded = path.expanduser()
    if not expanded.exists():
        raise FileNotFoundError(f"Missing {description}: {expanded}")
    if not expanded.is_file():
        raise FileNotFoundError(f"Expected {description} file: {expanded}")
    return expanded


def _resolve_video_background_path(*, selection: VideoFrameSelection, background_filename: str) -> Path:
    video_dir = selection.frame_dir.parent.parent
    for candidate in (selection.frame_dir / background_filename, video_dir / background_filename):
        if candidate.exists() and candidate.is_file():
            return candidate.expanduser()
    raise FileNotFoundError(
        f"Missing background image {background_filename!r} for frame directory: {selection.frame_dir}"
    )


def _extract_frame_index(path: Path) -> int | None:
    parent_name = path.parent.name
    return int(parent_name) if parent_name.isdigit() else None


if __name__ == "__main__":
    main()
