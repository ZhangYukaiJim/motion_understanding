from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import cv2
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for candidate in (SRC_ROOT, SCRIPTS_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from motion_understanding.data import load_pose_depth_tensors  # noqa: E402
from motion_understanding.data.transforms import build_image_transform  # noqa: E402
from motion_understanding.evaluation import load_student_model_from_checkpoint  # noqa: E402
from motion_understanding.inference import StudentVisionTower  # noqa: E402
from motion_understanding.inference.vlm_hosts import build_vlm_host  # noqa: E402
from motion_understanding.utils import load_experiment_config, load_rgb_image  # noqa: E402
from motion_understanding.utils.config import _load_yaml  # noqa: E402
from train import build_model_config  # noqa: E402


PROMPT = (
    "Describe the visible human activity across these video frames in one or two concise sentences. "
    "Account for all people or groups, focusing on their actions, interactions with one another, relevant objects, "
    "and relationships to the scene. Do not describe clothing, physical appearance, demographic traits, or identity. "
    "State only what can be observed; do not infer intentions or hidden events."
)
SETTINGS = ("native", "native_masked", "native_mesh_overlay", "dynamic", "static")
SETTING_LABELS = {
    "native": "Native VLM",
    "native_masked": "Native VLM (masked people)",
    "native_mesh_overlay": "Native VLM (mesh overlay)",
    "dynamic": "Ours (dynamic background)",
    "static": "Ours (static background)",
}
FRAME_COUNT_FALLBACKS = (30, 24, 20, 16, 12)
FFMPEG_BINARY = Path(
    "/home/yzhanghe/.cache/uv/archive-v0/_yeK4fXs9-8KR6mz_VU7D/imageio_ffmpeg/binaries/"
    "ffmpeg-linux-x86_64-v7.0.2"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=REPO_ROOT / "configs/experiment/person_in_context_full_pose_depth_gated_query_decoder_so400m_v1.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT
        / "outputs/person_in_context_full_pose_depth_gated_query_decoder_so400m_v1/"
        "person_in_context_full_pose_depth_gated_query_decoder_so400m_v1/version_7/checkpoints/"
        "epoch=005-step=015500.ckpt",
    )
    parser.add_argument(
        "--vlm-config",
        type=Path,
        default=REPO_ROOT / "configs/vlm/gemma3_4b_siglip_so400m.yaml",
    )
    parser.add_argument("--student-device", default="cuda:0")
    parser.add_argument("--vlm-device", default="cuda:1")
    parser.add_argument(
        "--settings",
        default=",".join(SETTINGS),
        help="Comma-separated settings to run",
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge newly generated settings into output-root/predictions.jsonl",
    )
    return parser.parse_args()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def select_evenly(items: list[Any], count: int) -> list[Any]:
    if count >= len(items):
        return list(items)
    indices = [round(index * (len(items) - 1) / (count - 1)) for index in range(count)]
    return [items[index] for index in indices]


def load_video_inputs(video_dir: Path) -> dict[str, Any]:
    manifest = json.loads((video_dir / "preprocess_manifest.json").read_text(encoding="utf-8"))
    frames = sorted(manifest["frames"], key=lambda item: item["output_frame_index"])
    expected_count = int(manifest["sampling"]["target_count"])
    if len(frames) != expected_count:
        raise ValueError(f"Expected {expected_count} preprocessed frames for {video_dir.name}, got {len(frames)}")
    return {"manifest": manifest, "frames": frames}


def load_student(experiment: dict[str, Any], checkpoint: Path, device: torch.device):
    model_config = build_model_config(experiment["model"])
    student = load_student_model_from_checkpoint(model_config=model_config, checkpoint_path=checkpoint)
    student.to(device)
    student.eval()
    return student


def build_host(vlm_config_path: Path, vlm_device: str):
    config = _load_yaml(vlm_config_path)
    config["device"] = vlm_device
    config["torch_dtype"] = "bfloat16"
    return build_vlm_host(config), config


def prepare_student_inputs(
    *,
    student,
    frames: list[dict[str, Any]],
    setting: str,
    student_device: torch.device,
) -> tuple[list[Image.Image], dict[str, torch.Tensor], dict[str, Any]]:
    transform = build_image_transform(student.image_encoder.input_image_size)
    scene_images: list[torch.Tensor] = []
    placeholder_images: list[Image.Image] = []
    pose_depth_images: list[torch.Tensor] = []
    pose_vectors: list[torch.Tensor] = []
    background_paths: list[str] = []
    depth_paths: list[str] = []
    pose_paths: list[str] = []
    for record in frames:
        frame_dir = Path(record["frame_dir"])
        background_name = "background_dynamic.jpg" if setting == "dynamic" else "background_static.jpg"
        background_path = frame_dir / background_name
        background_image = load_rgb_image(background_path)
        placeholder_images.append(background_image)
        scene_images.append(transform(background_image))
        background_paths.append(str(background_path.resolve()))
        depth_path = frame_dir / "depth.npz"
        depth_paths.append(str(depth_path.resolve()))
        pose_depth_images.append(
            load_pose_depth_tensors(
                depth_path,
                image_size=int(student.pose_depth_encoder.input_image_size),
                depth_max_meters=10.0,
            )["pose_depth_image"]
        )
        pose_path = frame_dir / "mhr_pose.npz"
        pose_paths.append(str(pose_path.resolve()))
        with np.load(pose_path, allow_pickle=False) as payload:
            pose_vectors.append(torch.from_numpy(np.asarray(payload["mhr_model_params"][0], dtype=np.float32)))
    bridge_inputs = {
        "scene_image": torch.stack(scene_images).to(student_device),
        "pose": torch.stack(pose_vectors).to(student_device),
        "pose_depth_image": torch.stack(pose_depth_images).to(student_device),
    }
    provenance = {
        "background_paths": background_paths,
        "depth_npz_paths": depth_paths,
        "pose_npz_paths": pose_paths,
    }
    return placeholder_images, bridge_inputs, provenance


def prepare_native_condition_images(
    frames: list[dict[str, Any]],
    *,
    setting: str,
) -> list[Path]:
    if setting == "native":
        return [Path(record["frame_dir"]) / "frame.jpg" for record in frames]
    if setting == "native_masked":
        output_paths = []
        for record in frames:
            frame_dir = Path(record["frame_dir"])
            output_path = frame_dir / "native_masked.png"
            frame = cv2.imread(str(frame_dir / "frame.jpg"), cv2.IMREAD_COLOR)
            mask = _load_visible_person_mask(frame_dir, dilation_pixels=1)
            if frame is None:
                raise ValueError(f"Unable to load black-mask inputs from {frame_dir}")
            masked = frame.copy()
            masked[mask] = 0
            cv2.imwrite(str(output_path), masked)
            output_paths.append(output_path)
        return output_paths
    if setting != "native_mesh_overlay":
        raise ValueError(f"Unsupported native condition: {setting}")

    valid_depths = []
    for record in frames:
        with np.load(Path(record["frame_dir"]) / "depth.npz", allow_pickle=False) as payload:
            depth = np.asarray(payload["depth"], dtype=np.float32)
            mask = np.asarray(payload["mask"]) > 0
        valid = mask & np.isfinite(depth) & (depth > 0)
        if np.any(valid):
            valid_depths.append(depth[valid])
    if not valid_depths:
        raise ValueError("No valid mesh depth pixels for native_mesh_overlay")
    near, far = np.percentile(np.concatenate(valid_depths), [2.0, 98.0])
    if far <= near:
        far = near + 1e-3

    output_paths = []
    for record in frames:
        frame_dir = Path(record["frame_dir"])
        output_path = frame_dir / "native_mesh_overlay.png"
        background_path = frame_dir / "native_mesh_overlay_background.png"
        frame = cv2.imread(str(frame_dir / "frame.jpg"), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Unable to load original frame from {frame_dir}")
        visible_mask = _load_visible_person_mask(frame_dir, dilation_pixels=0)
        manifest = json.loads((frame_dir.parents[1] / "preprocess_manifest.json").read_text(encoding="utf-8"))
        fixed_rgb = np.asarray(manifest["backgrounds"]["fixed_median_rgb"], dtype=np.uint8)
        background = frame.copy()
        background[visible_mask] = fixed_rgb[::-1]
        cv2.imwrite(str(background_path), background)
        with np.load(frame_dir / "depth.npz", allow_pickle=False) as payload:
            depth = np.asarray(payload["depth"], dtype=np.float32)
            depth_mask = np.asarray(payload["mask"]) > 0
        overlay_mask = visible_mask & depth_mask & np.isfinite(depth) & (depth > 0)
        normalized = 1.0 - np.clip((depth - near) / (far - near), 0.0, 1.0)
        mesh = cv2.applyColorMap(np.round(normalized * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        overlay = background.copy()
        overlay[overlay_mask] = np.round(
            0.15 * background[overlay_mask] + 0.85 * mesh[overlay_mask]
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            overlay_mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)
        cv2.imwrite(str(output_path), overlay)
        output_paths.append(output_path)
    return output_paths


def _load_visible_person_mask(frame_dir: Path, *, dilation_pixels: int) -> np.ndarray:
    with np.load(frame_dir / "segmentation_masks.npz", allow_pickle=False) as payload:
        masks = np.asarray(payload["masks"])
    if masks.ndim != 3 or masks.shape[0] < 1:
        raise ValueError(f"Expected segmentation masks [N, H, W] in {frame_dir}, got {masks.shape}")
    visible_mask = np.any(masks > 0, axis=0).astype(np.uint8)
    if dilation_pixels > 0:
        kernel_size = 2 * dilation_pixels + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        visible_mask = cv2.dilate(visible_mask, kernel, iterations=1)
    return visible_mask > 0


def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def run_one(
    *,
    host,
    student,
    video_dir: Path,
    video_inputs: dict[str, Any],
    setting: str,
    student_device: torch.device,
) -> dict[str, Any]:
    all_frames = video_inputs["frames"]
    attempts = []
    requested_count = len(all_frames)
    fallback_counts = [requested_count, *(count for count in FRAME_COUNT_FALLBACKS if count < requested_count)]
    for count in dict.fromkeys(fallback_counts):
        frames = select_evenly(all_frames, count)
        try:
            if setting in {"native", "native_masked", "native_mesh_overlay"}:
                input_paths = prepare_native_condition_images(frames, setting=setting)
                images = [load_rgb_image(path) for path in input_paths]
                result = host.generate_multi_image(prompt=PROMPT, images=images, mode="native")
                provenance = {"frame_paths": [str(path.resolve()) for path in input_paths]}
            else:
                images, bridge_inputs, provenance = prepare_student_inputs(
                    student=student,
                    frames=frames,
                    setting=setting,
                    student_device=student_device,
                )
                result = host.generate_multi_image(
                    prompt=PROMPT,
                    images=images,
                    mode="student_swap",
                    bridge=StudentVisionTower(student),
                    bridge_inputs=bridge_inputs,
                )
            attempts.append({"frame_count": count, "status": "success"})
            return {
                "schema_version": "video_caption_demo_prediction_v1",
                "video_id": video_dir.name,
                "setting": setting,
                "prompt": PROMPT,
                "requested_frame_count": requested_count,
                "frame_count": count,
                "frame_indices": [record["output_frame_index"] for record in frames],
                "source_frame_indices": [record["source_frame_index"] for record in frames],
                "source_timestamps_seconds": [record["source_timestamp_seconds"] for record in frames],
                "response": result.response,
                "backend": result.backend,
                "host_model": result.host_model,
                "mode": result.mode,
                "attempts": attempts,
                "preprocess_manifest": str((video_dir / "preprocess_manifest.json").resolve()),
                **provenance,
                "created_at": utc_now_iso(),
            }
        except Exception as exc:
            attempts.append(
                {"frame_count": count, "status": "oom" if is_oom(exc) else "failed", "error": str(exc)}
            )
            if not is_oom(exc):
                raise
            torch.cuda.empty_cache()
            gc.collect()
    raise RuntimeError(f"All frame-count attempts OOM for {video_dir.name}/{setting}: {attempts}")


def write_outputs(output_root: Path, records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_root / "predictions.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    csv_path = output_root / "predictions.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("video_id", "setting", "frame_count", "response", "host_model", "source_timestamps_seconds"),
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "video_id": record["video_id"],
                    "setting": record["setting"],
                    "frame_count": record["frame_count"],
                    "response": record["response"],
                    "host_model": record["host_model"],
                    "source_timestamps_seconds": json.dumps(record["source_timestamps_seconds"]),
                }
            )
    gpu_inventory = [
        {
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
        }
        for index in range(torch.cuda.device_count())
    ]
    manifest = {
        "schema_version": "video_caption_demo_phase1_v1",
        "prompt": PROMPT,
        "sampling": [
            json.loads(Path(path).read_text(encoding="utf-8"))["sampling"]
            for path in sorted({record["preprocess_manifest"] for record in records})
        ],
        "settings": list(SETTINGS),
        "videos": sorted({record["video_id"] for record in records}),
        "experiment_config": str(args.experiment_config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "vlm_config": str(args.vlm_config.resolve()),
        "student_device": args.student_device,
        "vlm_device": args.vlm_device,
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpus": gpu_inventory,
        "num_predictions": len(records),
        "all_runs_used_requested_frames": all(
            record["frame_count"] == record["requested_frame_count"] for record in records
        ),
        "preprocess_manifests": sorted({record["preprocess_manifest"] for record in records}),
        "created_at": utc_now_iso(),
    }
    (output_root / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )


def _encode_webm(frame_paths: list[Path], output_path: Path, *, fps: float) -> None:
    if not frame_paths:
        raise ValueError(f"Cannot encode an empty image sequence: {output_path}")
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"Unable to read video frame: {frame_paths[0]}")
    height, width = first.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"VP90"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create VP9 WebM: {output_path}")
    try:
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None or tuple(frame.shape[:2]) != (height, width):
                raise ValueError(f"Invalid video frame {frame_path}")
            writer.write(frame)
    finally:
        writer.release()


def _transcode_h264(webm_path: Path) -> Path:
    if not FFMPEG_BINARY.is_file():
        raise FileNotFoundError(f"Cached FFmpeg binary is unavailable: {FFMPEG_BINARY}")
    mp4_path = webm_path.with_suffix(".mp4")
    subprocess.run(
        [
            str(FFMPEG_BINARY),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(webm_path),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ],
        check=True,
    )
    return mp4_path


def _encode_mesh_webm(frame_records: list[dict[str, Any]], output_path: Path, *, fps: float) -> None:
    valid_depths = []
    for record in frame_records:
        with np.load(Path(record["frame_dir"]) / "depth.npz", allow_pickle=False) as payload:
            depth = np.asarray(payload["depth"], dtype=np.float32)
            mask = np.asarray(payload["mask"]) > 0
        valid = mask & np.isfinite(depth) & (depth > 0)
        if np.any(valid):
            valid_depths.append(depth[valid])
    if not valid_depths:
        raise ValueError(f"No valid mesh depth pixels for {output_path}")
    all_depths = np.concatenate(valid_depths)
    near, far = np.percentile(all_depths, [2.0, 98.0])
    if far <= near:
        far = near + 1e-3
    first_frame = cv2.imread(str(Path(frame_records[0]["frame_dir"]) / "frame.jpg"), cv2.IMREAD_COLOR)
    if first_frame is None:
        raise ValueError(f"Unable to read mesh reference frame for {output_path}")
    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"VP90"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create mesh VP9 WebM: {output_path}")
    try:
        for record in frame_records:
            with np.load(Path(record["frame_dir"]) / "depth.npz", allow_pickle=False) as payload:
                depth = np.asarray(payload["depth"], dtype=np.float32)
                mask = np.asarray(payload["mask"]) > 0
            normalized = 1.0 - np.clip((depth - near) / (far - near), 0.0, 1.0)
            colored = cv2.applyColorMap(np.round(normalized * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
            colored[~mask] = 0
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(colored, contours, -1, (255, 255, 255), 1)
            writer.write(colored)
    finally:
        writer.release()


def _video_tag(mp4_path: str, webm_path: str, label: str, *, sync_group: str | None = None) -> str:
    sync_attribute = f' data-sync-group="{escape(sync_group)}"' if sync_group is not None else ""
    return (
        f'<figure><video controls loop muted playsinline preload="metadata" aria-label="{escape(label)}"{sync_attribute}>'
        f'<source src="{escape(mp4_path)}" type="video/mp4">'
        f'<source src="{escape(webm_path)}" type="video/webm">'
        'This browser cannot play the generated input video.</video>'
        f'<figcaption>{escape(label)} · <a href="{escape(mp4_path)}">open MP4</a></figcaption></figure>'
    )


def render_html(output_root: Path, records: list[dict[str, Any]], artifacts_root: Path) -> None:
    assets_dir = output_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["video_id"], {})[record["setting"]] = record
    cards = []
    for video_id, setting_records in grouped.items():
        video_assets = assets_dir / video_id
        video_assets.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((artifacts_root / video_id / "preprocess_manifest.json").read_text(encoding="utf-8"))
        frame_map = {int(frame["output_frame_index"]): frame for frame in manifest["frames"]}
        sample_fps = float(manifest["sampling"].get("sample_fps", 1.0))
        native_frames = [frame_map[index] for index in setting_records["native"]["frame_indices"]]
        native_masked_frames = [frame_map[index] for index in setting_records["native_masked"]["frame_indices"]]
        native_mesh_overlay_frames = [
            frame_map[index] for index in setting_records["native_mesh_overlay"]["frame_indices"]
        ]
        dynamic_frames = [frame_map[index] for index in setting_records["dynamic"]["frame_indices"]]
        static_frames = [frame_map[index] for index in setting_records["static"]["frame_indices"]]
        native_video = video_assets / "native_input.webm"
        native_masked_video = video_assets / "native_masked_input.webm"
        native_mesh_overlay_video = video_assets / "native_mesh_overlay_input.webm"
        dynamic_video = video_assets / "dynamic_background_input.webm"
        dynamic_mesh_video = video_assets / "dynamic_mesh_input.webm"
        static_mesh_video = video_assets / "static_mesh_input.webm"
        _encode_webm([Path(frame["frame_dir"]) / "frame.jpg" for frame in native_frames], native_video, fps=sample_fps)
        _encode_webm(
            [Path(frame["frame_dir"]) / "native_masked.png" for frame in native_masked_frames],
            native_masked_video,
            fps=sample_fps,
        )
        _encode_webm(
            [Path(frame["frame_dir"]) / "native_mesh_overlay.png" for frame in native_mesh_overlay_frames],
            native_mesh_overlay_video,
            fps=sample_fps,
        )
        _encode_webm(
            [Path(frame["frame_dir"]) / "background_dynamic.jpg" for frame in dynamic_frames],
            dynamic_video,
            fps=sample_fps,
        )
        _encode_mesh_webm(dynamic_frames, dynamic_mesh_video, fps=sample_fps)
        _encode_mesh_webm(static_frames, static_mesh_video, fps=sample_fps)
        native_mp4 = _transcode_h264(native_video)
        native_masked_mp4 = _transcode_h264(native_masked_video)
        native_mesh_overlay_mp4 = _transcode_h264(native_mesh_overlay_video)
        dynamic_mp4 = _transcode_h264(dynamic_video)
        dynamic_mesh_mp4 = _transcode_h264(dynamic_mesh_video)
        static_mesh_mp4 = _transcode_h264(static_mesh_video)
        static_source = artifacts_root / video_id / "background_static.jpg"
        static_target = video_assets / "background_static.jpg"
        shutil.copy2(static_source, static_target)
        setting_cards = []
        sync_group = f"{video_id}-inputs"
        for setting in SETTINGS:
            record = setting_records[setting]
            if setting == "native":
                media = _video_tag(
                    native_mp4.relative_to(output_root).as_posix(),
                    native_video.relative_to(output_root).as_posix(),
                    "Sampled original RGB input",
                    sync_group=sync_group,
                )
            elif setting == "native_masked":
                media = _video_tag(
                    native_masked_mp4.relative_to(output_root).as_posix(),
                    native_masked_video.relative_to(output_root).as_posix(),
                    "Original RGB with all detected people black-masked",
                    sync_group=sync_group,
                )
            elif setting == "native_mesh_overlay":
                media = _video_tag(
                    native_mesh_overlay_mp4.relative_to(output_root).as_posix(),
                    native_mesh_overlay_video.relative_to(output_root).as_posix(),
                    "Colorized human mesh depth over dynamic background",
                    sync_group=sync_group,
                )
            elif setting == "dynamic":
                media = (
                    _video_tag(
                        dynamic_mp4.relative_to(output_root).as_posix(),
                        dynamic_video.relative_to(output_root).as_posix(),
                        "Dynamic person-masked background",
                        sync_group=sync_group,
                    )
                    + _video_tag(
                        dynamic_mesh_mp4.relative_to(output_root).as_posix(),
                        dynamic_mesh_video.relative_to(output_root).as_posix(),
                        "Human mesh depth input",
                        sync_group=sync_group,
                    )
                )
            else:
                media = (
                    f'<figure><img src="{escape(static_target.relative_to(output_root).as_posix())}" '
                    f'alt="Static temporal-median background for {escape(video_id)}" loading="lazy">'
                    '<figcaption>Static temporal-median background</figcaption></figure>'
                    + _video_tag(
                        static_mesh_mp4.relative_to(output_root).as_posix(),
                        static_mesh_video.relative_to(output_root).as_posix(),
                        "Human mesh depth input",
                        sync_group=sync_group,
                    )
                )
            setting_cards.append(
                f'<article data-condition="{escape(setting)}"><h3>{escape(SETTING_LABELS[setting])}</h3>'
                f'<div class="media">{media}</div>'
                f'<p class="response">{escape(record["response"])}</p>'
                f'<small>{record["frame_count"]} frames at {sample_fps:g} FPS, {escape(record["mode"])}</small></article>'
            )
        cards.append(
            f'<section><h2>{escape(video_id)}</h2><p>{escape(manifest["sampling"]["description"])}</p>'
            f'<div class="settings">{"".join(setting_cards)}</div></section>'
        )
    condition_options = "".join(
        f'<label class="condition-option"><input type="checkbox" name="visible-condition" '
        f'value="{escape(setting)}" checked><span>{escape(SETTING_LABELS[setting])}</span></label>'
        for setting in SETTINGS
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Video caption comparison</title><style>
*{{box-sizing:border-box}}body{{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:2rem;line-height:1.5}}
main{{max-width:1600px;margin:auto}}section{{background:#1b1b1b;border:1px solid #333;border-radius:14px;padding:1.25rem;margin:1.5rem 0}}
.condition-selector{{position:sticky;top:.75rem;z-index:10;background:rgba(27,27,27,.96);border:1px solid #444;border-radius:14px;padding:1rem 1.15rem;box-shadow:0 12px 32px rgba(0,0,0,.35);backdrop-filter:blur(10px)}}
.condition-selector fieldset{{border:0;margin:0;padding:0}}.condition-selector legend{{font-weight:700;margin-bottom:.65rem}}.condition-options{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,13rem),1fr));gap:.5rem}}
.condition-option{{display:flex;align-items:center;gap:.55rem;min-height:2.6rem;padding:.45rem .65rem;background:#252525;border:1px solid #3d3d3d;border-radius:8px;cursor:pointer}}.condition-option:has(input:checked){{border-color:#6ca8e8;background:#1e3144}}.condition-option:has(input:disabled){{cursor:default}}.condition-option input{{width:1.1rem;height:1.1rem;accent-color:#6ca8e8}}.condition-option:focus-within{{outline:2px solid #9bcfff;outline-offset:2px}}.selector-footer{{display:flex;align-items:center;justify-content:space-between;gap:1rem;margin-top:.7rem}}#condition-status{{color:#bbb;margin:0}}button{{border:1px solid #5b7694;border-radius:7px;background:#24384c;color:#eef7ff;padding:.45rem .8rem;font:inherit;cursor:pointer}}button:hover{{background:#304d69}}button:focus-visible{{outline:2px solid #9bcfff;outline-offset:2px}}
.settings{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,24rem),1fr));gap:1rem}}article{{background:#252525;padding:1rem;border-radius:10px}}article[hidden]{{display:none}}.media{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,18rem),1fr));gap:.6rem}}figure{{margin:0}}video,img{{width:100%;aspect-ratio:16/9;object-fit:contain;background:#000;border-radius:7px}}figcaption{{color:#aaa;font-size:.9rem;margin-top:.25rem}}.response{{white-space:pre-wrap}}
h1,h2,h3{{margin-top:0}}a{{color:#8dc5ff}}small{{color:#aaa}}code{{color:#b8e994}}@media(max-width:640px){{body{{padding:1rem}}section{{padding:.8rem}}.condition-selector{{position:static;padding:.85rem}}.selector-footer{{align-items:flex-start;flex-direction:column}}}}
</style></head><body><main><h1>Video caption comparison</h1><p><code>{escape(PROMPT)}</code></p>
<aside class="condition-selector" aria-label="Condition display controls"><fieldset><legend>Conditions shown</legend>
<div class="condition-options">{condition_options}</div></fieldset><div class="selector-footer">
<p id="condition-status" aria-live="polite"></p><button id="show-all-conditions" type="button">Show all</button></div></aside>
{''.join(cards)}</main>
<script>
const CONDITION_STORAGE_KEY = 'video-caption-demo:visible-conditions:v1';
const conditionInputs = Array.from(document.querySelectorAll('input[name="visible-condition"]'));
const conditionArticles = Array.from(document.querySelectorAll('article[data-condition]'));
const conditionStatus = document.getElementById('condition-status');
const showAllButton = document.getElementById('show-all-conditions');
const syncGroups = new Map();
document.querySelectorAll('video[data-sync-group]').forEach((video) => {{
  const group = video.dataset.syncGroup;
  if (!syncGroups.has(group)) syncGroups.set(group, []);
  syncGroups.get(group).push(video);
}});

const syncLocks = new Set();
const isVideoVisible = (video) => !video.closest('article').hidden;
const visibleGroupVideos = (group) => (syncGroups.get(group) || []).filter(isVideoVisible);

syncGroups.forEach((videos) => {{
  if (videos.length < 2) return;

  const applyToPeers = (source, operation) => {{
    const group = source.dataset.syncGroup;
    if (!isVideoVisible(source) || syncLocks.has(group)) return;
    syncLocks.add(group);
    visibleGroupVideos(group).forEach((target) => {{
      if (target !== source) operation(target);
    }});
    window.setTimeout(() => syncLocks.delete(group), 100);
  }};

  const syncTime = (source, force = false) => {{
    applyToPeers(source, (target) => {{
      if (force || Math.abs(target.currentTime - source.currentTime) > 0.08) {{
        target.currentTime = source.currentTime;
      }}
      target.playbackRate = source.playbackRate;
    }});
  }};

  videos.forEach((video) => {{
    video.addEventListener('play', () => {{
      applyToPeers(video, (target) => {{
        target.currentTime = video.currentTime;
        target.playbackRate = video.playbackRate;
        target.play().catch(() => {{}});
      }});
    }});
    video.addEventListener('pause', () => {{
      applyToPeers(video, (target) => target.pause());
    }});
    video.addEventListener('seeking', () => syncTime(video, true));
    video.addEventListener('seeked', () => syncTime(video, true));
    video.addEventListener('ratechange', () => {{
      applyToPeers(video, (target) => {{ target.playbackRate = video.playbackRate; }});
    }});
    video.addEventListener('timeupdate', () => syncTime(video));
  }});
}});

const readStoredConditions = () => {{
  try {{
    const stored = JSON.parse(window.localStorage.getItem(CONDITION_STORAGE_KEY));
    const validValues = new Set(conditionInputs.map((input) => input.value));
    if (Array.isArray(stored) && stored.length > 0 && stored.every((value) => validValues.has(value))) {{
      return new Set(stored);
    }}
  }} catch (_error) {{}}
  return null;
}};

const writeStoredConditions = (selected) => {{
  try {{ window.localStorage.setItem(CONDITION_STORAGE_KEY, JSON.stringify(Array.from(selected))); }} catch (_error) {{}}
}};

const alignShownVideos = (article) => {{
  article.querySelectorAll('video[data-sync-group]').forEach((video) => {{
    const group = video.dataset.syncGroup;
    const peers = visibleGroupVideos(group).filter((candidate) => candidate !== video);
    const leader = peers.find((candidate) => !candidate.paused) || peers[0];
    if (!leader) return;
    video.currentTime = leader.currentTime;
    video.playbackRate = leader.playbackRate;
    if (!leader.paused) video.play().catch(() => {{}});
  }});
}};

const applyConditionSelection = (persist = true) => {{
  let selected = new Set(conditionInputs.filter((input) => input.checked).map((input) => input.value));
  if (selected.size === 0 && conditionInputs.length > 0) {{
    conditionInputs[0].checked = true;
    selected = new Set([conditionInputs[0].value]);
  }}
  conditionInputs.forEach((input) => {{ input.disabled = input.checked && selected.size === 1; }});
  conditionArticles.forEach((article) => {{
    const shouldShow = selected.has(article.dataset.condition);
    const wasHidden = article.hidden;
    article.hidden = !shouldShow;
    if (!shouldShow) article.querySelectorAll('video').forEach((video) => video.pause());
    if (shouldShow && wasHidden) alignShownVideos(article);
  }});
  conditionStatus.textContent = 'Showing ' + selected.size + ' of ' + conditionInputs.length + ' conditions.';
  if (persist) writeStoredConditions(selected);
}};

const storedConditions = readStoredConditions();
if (storedConditions) conditionInputs.forEach((input) => {{ input.checked = storedConditions.has(input.value); }});
conditionInputs.forEach((input) => input.addEventListener('change', () => applyConditionSelection()));
showAllButton.addEventListener('click', () => {{
  conditionInputs.forEach((input) => {{ input.checked = true; }});
  applyConditionSelection();
}});
applyConditionSelection(false);
</script></body></html>"""
    (output_root / "index.html").write_text(html, encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    artifacts_root = args.artifacts_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    experiment = load_experiment_config(args.experiment_config)
    student_device = torch.device(args.student_device)
    selected_settings = tuple(setting.strip() for setting in args.settings.split(",") if setting.strip())
    invalid_settings = sorted(set(selected_settings).difference(SETTINGS))
    if invalid_settings:
        raise ValueError(f"Unknown settings: {invalid_settings}; expected a subset of {SETTINGS}")
    if not selected_settings:
        raise ValueError("At least one setting must be selected")
    needs_student = any(setting in {"dynamic", "static"} for setting in selected_settings)
    student = (
        load_student(experiment, args.checkpoint.expanduser().resolve(), student_device)
        if needs_student
        else None
    )
    host, _host_config = build_host(args.vlm_config.expanduser().resolve(), args.vlm_device)
    video_dirs = sorted(path for path in artifacts_root.iterdir() if (path / "preprocess_manifest.json").exists())
    if len(video_dirs) != 3:
        raise ValueError(f"Expected exactly 3 preprocessed videos, found {len(video_dirs)}")
    records = []
    if args.merge_existing and (output_root / "predictions.jsonl").exists():
        records = [
            json.loads(line)
            for line in (output_root / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    records_by_key = {(record["video_id"], record["setting"]): record for record in records}
    for video_dir in video_dirs:
        inputs = load_video_inputs(video_dir)
        for setting in selected_settings:
            print(json.dumps({"event": "inference_started", "video": video_dir.name, "setting": setting}), flush=True)
            record = run_one(
                host=host,
                student=student,
                video_dir=video_dir,
                video_inputs=inputs,
                setting=setting,
                student_device=student_device,
            )
            records_by_key[(record["video_id"], record["setting"])] = record
            output_root.mkdir(parents=True, exist_ok=True)
            (output_root / f"{video_dir.name}__{setting}.json").write_text(
                json.dumps(record, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
            )
            print(json.dumps({"event": "inference_finished", **record}), flush=True)
    records = [
        records_by_key[(video_dir.name, setting)]
        for video_dir in video_dirs
        for setting in SETTINGS
        if (video_dir.name, setting) in records_by_key
    ]
    expected_keys = {(video_dir.name, setting) for video_dir in video_dirs for setting in SETTINGS}
    if set(records_by_key) != expected_keys:
        missing = sorted(expected_keys.difference(records_by_key))
        raise ValueError(
            "Complete HTML rendering requires all settings. "
            f"Missing {missing}; use --merge-existing when adding a subset."
        )
    write_outputs(output_root, records, args)
    render_html(output_root, records, artifacts_root)


if __name__ == "__main__":
    run(parse_args())
