#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule
from motion_understanding.evaluation import CaptionEvalConfig
from motion_understanding.data.teacher_embeddings import teacher_embedding_key
from motion_understanding.lightning import (
    CaptionEvalValidationCallback,
    PoseImageDistillLightningModule,
    PoseImageOptimizationConfig,
    TrainingCaptionEvalConfig,
)
from motion_understanding.losses import EmbeddingMatchLossConfig
from motion_understanding.models import PoseImageEncoderConfig, build_pose_image_encoder_config
from motion_understanding.utils import build_loggers, load_experiment_config, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a pose-image distillation experiment")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment/pose_image_distillation_v1.yaml",
        help="Path to the experiment YAML file",
    )
    parser.add_argument("--manifest-path", type=str, default=None, help="Optional manifest override")
    parser.add_argument("--default-root-dir", type=str, default=None, help="Checkpoint/log root")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override trainer.max_epochs")
    parser.add_argument("--accelerator", type=str, default=None, help="Override trainer.accelerator")
    parser.add_argument("--devices", type=str, default=None, help="Override trainer.devices")
    parser.add_argument("--seed", type=int, default=None, help="Override data.seed")
    parser.add_argument("--fast-dev-run", action="store_true", help="Run a single fast-dev iteration")
    parser.add_argument("--test-after-train", action="store_true", help="Run test after fit")
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help="Initialize student weights without restoring optimizer or trainer state",
    )
    parser.add_argument(
        "--test-ckpt",
        type=str,
        choices=("best", "last", "current"),
        default="best",
        help="Checkpoint source for --test-after-train",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = load_experiment_config(args.config)
    data_config = build_data_config(experiment["data"], args)
    model_config = build_model_config(experiment["model"])
    configure_teacher_embeddings(data_config, model_config)
    loss_config = EmbeddingMatchLossConfig(**experiment["loss"])
    optimization_config = PoseImageOptimizationConfig(**experiment["optimizer"])

    seed_everything(data_config.seed)

    datamodule = PoseImageDataModule(data_config)
    module = PoseImageDistillLightningModule(
        model_config=model_config,
        loss_config=loss_config,
        optimization_config=optimization_config,
        use_precomputed_teacher_embeddings=data_config.load_teacher_embeddings,
    )
    if args.init_checkpoint is not None:
        initialize_student_from_checkpoint(module, args.init_checkpoint)

    trainer_config = build_trainer_config(
        experiment["trainer"],
        args,
        experiment=experiment,
        experiment_name=experiment["experiment_name"],
        data_config=data_config,
        model_config=model_config,
    )
    trainer = L.Trainer(**trainer_config)
    trainer.fit(module, datamodule=datamodule)

    if args.test_after_train:
        ckpt_path = resolve_test_ckpt_path(trainer, args.test_ckpt)
        trainer.test(model=None if ckpt_path else module, datamodule=datamodule, ckpt_path=ckpt_path)


def build_data_config(config: dict[str, Any], args: argparse.Namespace) -> PoseImageDataConfig:
    kwargs = dict(config)
    kwargs.pop("_config_path", None)
    if args.manifest_path is not None:
        kwargs["manifest_path"] = args.manifest_path
    if args.seed is not None:
        kwargs["seed"] = args.seed
    return PoseImageDataConfig(**kwargs)


def build_model_config(config: dict[str, Any]) -> PoseImageEncoderConfig:
    return build_pose_image_encoder_config(config)


def configure_teacher_embeddings(data_config: PoseImageDataConfig, model_config: PoseImageEncoderConfig) -> None:
    if not data_config.load_teacher_embeddings:
        return
    if data_config.teacher_embedding_key is None:
        data_config.teacher_embedding_key = teacher_embedding_key(model_config.teacher or None)
    data_config.teacher_embedding_num_tokens = model_config.num_tokens
    data_config.teacher_embedding_token_dim = model_config.token_dim


def initialize_student_from_checkpoint(module: PoseImageDistillLightningModule, checkpoint_path: str | Path) -> None:
    checkpoint_file = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    student_state = {
        key.removeprefix("student."): value
        for key, value in state_dict.items()
        if key.startswith("student.")
    }
    if not student_state:
        raise KeyError(f"No student.* weights found in checkpoint {checkpoint_file}")
    module.student.load_state_dict(student_state, strict=True)
    print(json.dumps({"initialized_student_from": str(checkpoint_file)}, indent=2))


def build_trainer_config(
    config: dict[str, Any],
    args: argparse.Namespace,
    *,
    experiment: dict[str, Any],
    experiment_name: str,
    data_config: PoseImageDataConfig,
    model_config: PoseImageEncoderConfig,
) -> dict[str, Any]:
    trainer_kwargs = dict(config)
    trainer_kwargs.pop("_config_path", None)
    if args.max_epochs is not None:
        trainer_kwargs["max_epochs"] = args.max_epochs
    if args.accelerator is not None:
        trainer_kwargs["accelerator"] = args.accelerator
    if args.devices is not None:
        trainer_kwargs["devices"] = _parse_devices(args.devices)
    if args.fast_dev_run:
        trainer_kwargs["fast_dev_run"] = True

    root_dir = resolve_default_root_dir(args, experiment_name=experiment_name)
    loggers = build_loggers(root_dir, experiment_name)
    csv_logger = loggers[0] if isinstance(loggers, list) else loggers
    checkpoint_monitor = str(trainer_kwargs.pop("checkpoint_monitor", "val/loss"))
    checkpoint_mode = str(trainer_kwargs.pop("checkpoint_mode", "min"))
    checkpoint = ModelCheckpoint(
        dirpath=str(Path(csv_logger.log_dir) / "checkpoints"),
        filename="{epoch:03d}-{step:06d}",
        monitor=checkpoint_monitor,
        mode=checkpoint_mode,
        save_top_k=1,
        save_last=True,
    )
    trainer_kwargs["default_root_dir"] = str(root_dir)
    trainer_kwargs["logger"] = loggers
    trainer_kwargs["callbacks"] = build_training_callbacks(
        checkpoint=checkpoint,
        experiment=experiment,
        experiment_name=experiment_name,
        data_config=data_config,
        model_config=model_config,
    )
    trainer_kwargs["inference_mode"] = False
    print(json.dumps({"default_root_dir": str(root_dir), "experiment_name": experiment_name}, indent=2))
    return trainer_kwargs


def build_training_callbacks(
    *,
    checkpoint: ModelCheckpoint,
    experiment: dict[str, Any],
    experiment_name: str,
    data_config: PoseImageDataConfig,
    model_config: PoseImageEncoderConfig,
) -> list[Any]:
    callbacks: list[Any] = [checkpoint]
    caption_defaults = dict(experiment.get("caption_eval") or {})
    train_validation_config = build_training_caption_eval_config(caption_defaults)
    if not train_validation_config.enabled:
        return callbacks
    callbacks.append(
        CaptionEvalValidationCallback(
            caption_eval_config=build_training_caption_eval_runtime_config(caption_defaults),
            train_validation_config=train_validation_config,
            model_config=model_config,
            data_config=data_config,
            experiment_name=experiment_name,
        )
    )
    return callbacks


def build_training_caption_eval_config(caption_defaults: dict[str, Any]) -> TrainingCaptionEvalConfig:
    return TrainingCaptionEvalConfig(**dict(caption_defaults.get("train_validation") or {}))


def build_training_caption_eval_runtime_config(caption_defaults: dict[str, Any]) -> CaptionEvalConfig:
    if "vlm_config" not in caption_defaults:
        raise KeyError("caption_eval.vlm_config is required when caption_eval.train_validation.enabled=true")
    return CaptionEvalConfig(
        mode=str(caption_defaults.get("mode", "student_swap")),
        prompt=str(
            caption_defaults.get(
                "prompt",
                "Write one concise sentence describing only the person's visible action. No reasoning, no bullet points, no extra commentary.",
            )
        ),
        vlm_config=str(caption_defaults["vlm_config"]),
        reference_caption_model_key=caption_defaults.get("reference_caption_model_key"),
        metrics=tuple(caption_defaults.get("metrics", ["rouge_l", "bleu", "bertscore"])),
        normalize=bool(caption_defaults.get("normalize", True)),
        normalization=str(caption_defaults.get("normalization", "caption_v1")),
        show_progress=bool(caption_defaults.get("show_progress", False)),
        bertscore_model_name=str(caption_defaults.get("bertscore_model_name", "roberta-large")),
    )


def resolve_default_root_dir(args: argparse.Namespace, *, experiment_name: str) -> Path:
    if args.default_root_dir is not None:
        return Path(args.default_root_dir).expanduser().resolve()
    return (REPO_ROOT / "outputs" / experiment_name).resolve()


def resolve_test_ckpt_path(trainer: L.Trainer, requested: str) -> str | None:
    if requested == "current":
        return None
    callback = getattr(trainer, "checkpoint_callback", None)
    if callback is None:
        return None
    if requested == "best":
        return getattr(callback, "best_model_path", None) or None
    return getattr(callback, "last_model_path", None) or None


def _parse_devices(raw: str) -> int | str | list[int]:
    text = raw.strip()
    if text.isdigit():
        return int(text)
    if "," in text:
        return [int(item.strip()) for item in text.split(",") if item.strip()]
    return text


if __name__ == "__main__":
    main()
