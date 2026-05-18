#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule
from motion_understanding.lightning import PoseImageDistillLightningModule, PoseImageOptimizationConfig
from motion_understanding.losses import EmbeddingMatchLossConfig
from motion_understanding.models import PoseImageEncoderConfig
from motion_understanding.utils import build_loggers, load_experiment_config, seed_everything
from motion_understanding.utils.config import _load_yaml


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
    loss_config = EmbeddingMatchLossConfig(**experiment["loss"])
    optimization_config = PoseImageOptimizationConfig(**experiment["optimizer"])

    seed_everything(data_config.seed)

    datamodule = PoseImageDataModule(data_config)
    module = PoseImageDistillLightningModule(
        model_config=model_config,
        loss_config=loss_config,
        optimization_config=optimization_config,
    )

    trainer_config = build_trainer_config(experiment["trainer"], args, experiment_name=experiment["experiment_name"])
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
    kwargs = dict(config)
    config_path = kwargs.pop("_config_path", None)
    teacher_config_ref = kwargs.pop("teacher_config", None)
    teacher = {}
    if teacher_config_ref is not None:
        teacher_path = Path(teacher_config_ref)
        if config_path is not None and not teacher_path.is_absolute():
            config_dir = Path(config_path).resolve().parent
            base_candidate = (config_dir / teacher_path).resolve()
            repo_candidate = (REPO_ROOT / teacher_path).resolve()
            teacher_path = base_candidate if base_candidate.exists() else repo_candidate
        teacher = _load_yaml(teacher_path)
    kwargs["teacher"] = teacher
    return PoseImageEncoderConfig(**kwargs)


def build_trainer_config(config: dict[str, Any], args: argparse.Namespace, *, experiment_name: str) -> dict[str, Any]:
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
    checkpoint = ModelCheckpoint(
        dirpath=str(Path(csv_logger.log_dir) / "checkpoints"),
        filename="{epoch:03d}-{step:06d}",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    trainer_kwargs["default_root_dir"] = str(root_dir)
    trainer_kwargs["logger"] = loggers
    trainer_kwargs["callbacks"] = [checkpoint]
    trainer_kwargs["inference_mode"] = False
    print(json.dumps({"default_root_dir": str(root_dir), "experiment_name": experiment_name}, indent=2))
    return trainer_kwargs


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
