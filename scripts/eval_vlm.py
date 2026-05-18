#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from motion_understanding.evaluation import EndToEndVLMEvaluator, VLMEvalRunConfig, load_eval_samples
from motion_understanding.inference.vlm_hosts import build_vlm_host
from motion_understanding.models import PoseImageEncoder, build_pose_image_encoder_config, build_teacher
from motion_understanding.utils import load_eval_config, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run end-to-end VLM evaluation with native or swapped vision sources")
    parser.add_argument("--config", type=str, default="configs/eval/gemma3_end2end_student.yaml")
    parser.add_argument("--mode", type=str, choices=("native", "teacher_swap", "student_swap"), default=None)
    parser.add_argument("--samples-path", type=str, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional student checkpoint override")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_eval_config(args.config)
    eval_settings = build_eval_settings(config, args)
    seed_everything(int(config["eval"].get("seed", 7)))

    host_config = dict(config["vlm"])
    host_config.pop("_config_path", None)
    if args.device is not None:
        host_config["device"] = args.device
    host = build_vlm_host(host_config)

    model_config = build_pose_image_encoder_config(config["model"])
    student = load_student_model(model_config=model_config, checkpoint_path=resolve_optional_path(config, args.checkpoint or config["model"].get("checkpoint_path")))
    teacher = build_teacher(model_config.teacher or None)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    evaluator = EndToEndVLMEvaluator(host=host, student=student, teacher=teacher)
    samples = load_eval_samples(eval_settings.samples_path, max_samples=eval_settings.max_samples)
    records = evaluator.run(samples=samples, config=eval_settings)

    print(
        json.dumps(
            {
                "config": str(Path(args.config).expanduser().resolve()),
                "mode": eval_settings.mode,
                "samples": len(records),
                "output_path": str(Path(eval_settings.output_path).expanduser().resolve()),
                "backend": host.backend_name,
            },
            indent=2,
        )
    )


def build_eval_settings(config: dict[str, Any], args: argparse.Namespace) -> VLMEvalRunConfig:
    eval_config = dict(config["eval"])
    base_dir = Path(config["config_path"]).resolve().parent
    mode = args.mode or eval_config.get("mode", "student_swap")
    samples_path = resolve_path(base_dir, args.samples_path or eval_config["samples_path"])
    output_path = resolve_path(base_dir, args.output_path or eval_config["output_path"])
    max_samples = args.max_samples if args.max_samples is not None else eval_config.get("max_samples")
    return VLMEvalRunConfig(
        mode=mode,
        samples_path=str(samples_path),
        output_path=str(output_path),
        max_samples=max_samples,
    )


def load_student_model(*, model_config, checkpoint_path: Path | None) -> PoseImageEncoder:
    student = PoseImageEncoder(model_config)
    if checkpoint_path is None:
        student.eval()
        return student
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    student_state = {
        key.removeprefix("student."): value
        for key, value in state_dict.items()
        if key == "student" or key.startswith("student.")
    }
    if not student_state:
        raise KeyError(f"No student.* weights found in checkpoint {checkpoint_path}")
    student.load_state_dict(student_state, strict=True)
    student.eval()
    return student


def resolve_path(base_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (base_dir / candidate).resolve()


def resolve_optional_path(config: dict[str, Any], raw_path: str | None) -> Path | None:
    if raw_path is None:
        return None
    return resolve_path(Path(config["config_path"]).resolve().parent, raw_path)


if __name__ == "__main__":
    main()
