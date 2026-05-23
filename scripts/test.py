#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lightning as L
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule, PoseImageDataset
from motion_understanding.data.splits import split_video_records
from motion_understanding.evaluation import CaptionEvalConfig, DatasetVLMEvaluator, load_student_model_from_checkpoint
from motion_understanding.inference.vlm_hosts import build_vlm_host
from motion_understanding.lightning import PoseImageDistillLightningModule, PoseImageOptimizationConfig
from motion_understanding.losses import EmbeddingMatchLossConfig
from motion_understanding.models import PoseImageEncoderConfig, build_teacher
from motion_understanding.utils import load_experiment_config, load_manifest, seed_everything
from motion_understanding.utils.config import _load_yaml
from train import build_data_config, build_model_config, configure_teacher_embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a pose-image distillation experiment")
    parser.add_argument("--config", type=str, default="configs/experiment/pose_image_distillation_v1.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--eval-mode", choices=("embedding", "caption"), default="embedding")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--vlm-config", type=str, default=None)
    parser.add_argument("--caption-output", type=str, default=None)
    parser.add_argument("--metrics-output", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--metric-batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = load_experiment_config(args.config)
    if args.eval_mode == "embedding":
        _run_embedding_eval(experiment=experiment, args=args)
        return
    _run_caption_eval(experiment=experiment, args=args)


def _run_embedding_eval(*, experiment: dict[str, Any], args: argparse.Namespace) -> None:
    data_config: PoseImageDataConfig = build_data_config(experiment["data"], argparse.Namespace(manifest_path=None, seed=None))
    if args.max_samples is not None:
        if args.split == "val":
            data_config.max_val_samples = args.max_samples
        else:
            data_config.max_test_samples = args.max_samples
    model_config: PoseImageEncoderConfig = build_model_config(experiment["model"])
    configure_teacher_embeddings(data_config, model_config)
    loss_config = EmbeddingMatchLossConfig(**experiment["loss"])
    optimization_config = PoseImageOptimizationConfig(**experiment["optimizer"])
    datamodule = PoseImageDataModule(data_config)
    if args.checkpoint is not None:
        module = PoseImageDistillLightningModule.load_from_checkpoint(
            args.checkpoint,
            model_config=model_config,
            loss_config=loss_config,
            optimization_config=optimization_config,
            use_precomputed_teacher_embeddings=data_config.load_teacher_embeddings,
        )
    else:
        module = PoseImageDistillLightningModule(
            model_config=model_config,
            loss_config=loss_config,
            optimization_config=optimization_config,
            use_precomputed_teacher_embeddings=data_config.load_teacher_embeddings,
        )
    trainer = L.Trainer(accelerator="auto", devices=1, logger=False)
    if args.split == "val":
        results = trainer.validate(module, datamodule=datamodule)
    else:
        results = trainer.test(module, datamodule=datamodule)
    print(json.dumps({"eval_mode": "embedding", "split": args.split, "results": results}, indent=2))


def _run_caption_eval(*, experiment: dict[str, Any], args: argparse.Namespace) -> None:
    caption_defaults = dict(experiment.get("caption_eval", {}))
    if not caption_defaults:
        raise KeyError("Caption evaluation requires a caption_eval section in the experiment config")
    if args.checkpoint is None:
        raise ValueError("Caption evaluation requires --checkpoint")
    data_config: PoseImageDataConfig = build_data_config(experiment["data"], argparse.Namespace(manifest_path=None, seed=None))
    data_config.load_reference_captions = True
    data_config.reference_caption_model_key = caption_defaults.get("reference_caption_model_key")
    if args.max_samples is not None:
        if args.split == "val":
            data_config.max_val_samples = args.max_samples
        else:
            data_config.max_test_samples = args.max_samples
    seed_everything(data_config.seed)
    dataset = _build_eval_dataset(data_config=data_config, split=args.split)

    model_config: PoseImageEncoderConfig = build_model_config(experiment["model"])
    configure_teacher_embeddings(data_config, model_config)
    student = load_student_model_from_checkpoint(model_config=model_config, checkpoint_path=args.checkpoint)
    eval_device = _resolve_caption_eval_device(args.device)
    student = student.to(eval_device)
    student.eval()
    teacher = None
    mode = str(caption_defaults.get("mode", "student_swap"))
    if mode == "teacher_swap":
        teacher = build_teacher(model_config.teacher or None)
        teacher = teacher.to(eval_device)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad = False

    vlm_config_value = args.vlm_config or caption_defaults["vlm_config"]
    vlm_config_path = Path(vlm_config_value).expanduser().resolve()
    vlm_config = _load_yaml(vlm_config_path)
    if args.device is not None:
        vlm_config["device"] = args.device
    host = build_vlm_host(vlm_config)
    batch_size = args.batch_size if args.batch_size is not None else int(caption_defaults.get("batch_size", 1))
    if batch_size < 1:
        raise ValueError("Caption evaluation batch_size must be >= 1")
    metric_batch_size = _resolve_metric_batch_size(args=args, caption_defaults=caption_defaults, batch_size=batch_size)
    if metric_batch_size is not None and metric_batch_size < 1:
        raise ValueError("Caption evaluation metric_batch_size must be >= 1")

    print(
        json.dumps(
            {
                "eval_mode": "caption_start",
                "mode": mode,
                "host_backend": getattr(host, "backend_name", type(host).__name__),
                "host_device_config": vlm_config.get("device", "auto"),
                "student_device": _describe_module_device(student),
                "teacher_device": None if teacher is None else _describe_module_device(teacher),
                "caption_batch_size": batch_size,
                "metric_batch_size": metric_batch_size,
            },
            indent=2,
        )
    )

    output_path = _resolve_output_path(
        args.caption_output or caption_defaults.get("output_path"),
        experiment_name=experiment["experiment_name"],
        split=args.split,
        fallback=REPO_ROOT / "outputs" / "eval" / f"{experiment['experiment_name']}_{args.split}_captions.jsonl",
    )
    metrics_output_path = _resolve_output_path(
        args.metrics_output or caption_defaults.get("metrics_path"),
        experiment_name=experiment["experiment_name"],
        split=args.split,
        fallback=REPO_ROOT / "outputs" / "eval" / f"{experiment['experiment_name']}_{args.split}_caption_metrics.json",
    )

    evaluator = DatasetVLMEvaluator(host=host, student=student, teacher=teacher)
    records, metrics_payload = evaluator.run(
        dataset=dataset,
        config=CaptionEvalConfig(
            mode=mode,
            prompt=str(
                caption_defaults.get(
                    "prompt",
                    "Write one concise sentence describing only the person's visible action. No reasoning, no bullet points, no extra commentary.",
                )
            ),
            output_path=str(output_path),
            metrics_output_path=str(metrics_output_path),
            metrics=tuple(caption_defaults.get("metrics", ["rouge_l", "bleu", "bertscore"])),
            normalize=bool(caption_defaults.get("normalize", True)),
            normalization=str(caption_defaults.get("normalization", "caption_v1")),
            max_samples=args.max_samples,
            batch_size=batch_size,
            metric_batch_size=metric_batch_size,
            show_progress=not bool(args.no_progress),
            bertscore_model_name=str(caption_defaults.get("bertscore_model_name", "roberta-large")),
            bertscore_device=str(eval_device),
        ),
    )
    print(
        json.dumps(
            {
                "eval_mode": "caption",
                "split": args.split,
                "mode": mode,
                "num_samples": len(records),
                "output_path": str(output_path),
                "metrics_output_path": str(metrics_output_path),
                "metrics": metrics_payload,
            },
            indent=2,
        )
    )


def _build_eval_dataset(*, data_config: PoseImageDataConfig, split: str) -> PoseImageDataset:
    manifest = load_manifest(data_config.manifest_path)
    video_records = list(manifest.get("videos", []))
    split_records = split_video_records(
        video_records,
        train_ratio=data_config.train_ratio,
        val_ratio=data_config.val_ratio,
        test_ratio=data_config.test_ratio,
        seed=data_config.seed,
    )
    dataset_kwargs = {
        "manifest_path": data_config.manifest_path,
        "video_records": split_records[split],
        "pose_key": data_config.pose_key,
        "person_selection": data_config.person_selection,
        "image_transform": None,
        "teacher_image_transform": None,
        "load_depth": data_config.load_depth,
        "depth_image_size": data_config.depth_image_size,
        "depth_max_meters": data_config.depth_max_meters,
        "pose_depth_channels": data_config.pose_depth_channels,
        "load_reference_captions": data_config.load_reference_captions,
        "reference_caption_model_key": data_config.reference_caption_model_key,
        "load_teacher_embeddings": data_config.load_teacher_embeddings,
        "teacher_embedding_key": data_config.teacher_embedding_key,
        "teacher_embedding_num_tokens": data_config.teacher_embedding_num_tokens,
        "teacher_embedding_token_dim": data_config.teacher_embedding_token_dim,
        "max_samples": data_config.max_val_samples if split == "val" else data_config.max_test_samples,
    }
    return PoseImageDataset(**dataset_kwargs)


def _resolve_output_path(raw_path: str | None, *, experiment_name: str, split: str, fallback: Path) -> Path:
    if raw_path is None:
        return fallback.resolve()
    resolved = raw_path.replace("${experiment_name}", experiment_name).replace("${split}", split)
    return Path(resolved).expanduser().resolve()


def _resolve_caption_eval_device(requested_device: str | None) -> torch.device:
    normalized = "auto" if requested_device is None else str(requested_device).strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA was requested for caption evaluation but is unavailable: {requested_device}")
        return torch.device(normalized)
    return torch.device(normalized)


def _resolve_metric_batch_size(*, args: argparse.Namespace, caption_defaults: dict[str, Any], batch_size: int | None) -> int | None:
    if args.metric_batch_size is not None:
        return int(args.metric_batch_size)
    if caption_defaults.get("metric_batch_size") is not None:
        return int(caption_defaults["metric_batch_size"])
    if batch_size is not None:
        return int(batch_size)
    return int(caption_defaults.get("batch_size", 1))


def _describe_module_device(module: torch.nn.Module) -> str:
    try:
        return str(next(module.parameters()).device)
    except StopIteration:
        return "cpu"


if __name__ == "__main__":
    main()
