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


class MinimalHost(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = torch.nn.Identity()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run student embedding prediction or single-sample VLM caption prediction")
    parser.add_argument("--config", type=str, default="configs/experiment/pose_image_distillation_v1.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--scene-image", type=str, required=True)
    parser.add_argument("--pose-npz", type=str, required=True)
    parser.add_argument("--depth-npz", type=str, default=None)
    parser.add_argument("--depth-max-meters", type=float, default=10.0)
    parser.add_argument("--person-index", type=int, default=0)
    parser.add_argument("--pose-key", type=str, default="mhr_model_params")
    parser.add_argument("--predict-mode", choices=("embedding", "caption"), default="embedding")
    parser.add_argument("--vlm-config", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--host-image", type=str, default=None)
    parser.add_argument("--caption-mode", choices=("student_swap", "native"), default="student_swap")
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = load_experiment_config(args.config)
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


if __name__ == "__main__":
    main()
