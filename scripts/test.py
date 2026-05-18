#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightning as L


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule
from motion_understanding.lightning import PoseImageDistillLightningModule, PoseImageOptimizationConfig
from motion_understanding.losses import EmbeddingMatchLossConfig
from motion_understanding.models import PoseImageEncoderConfig
from motion_understanding.utils import load_experiment_config
from train import build_data_config, build_model_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a pose-image distillation experiment")
    parser.add_argument("--config", type=str, default="configs/experiment/pose_image_distillation_v1.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = load_experiment_config(args.config)
    data_config: PoseImageDataConfig = build_data_config(experiment["data"], argparse.Namespace(manifest_path=None, seed=None))
    model_config: PoseImageEncoderConfig = build_model_config(experiment["model"])
    loss_config = EmbeddingMatchLossConfig(**experiment["loss"])
    optimization_config = PoseImageOptimizationConfig(**experiment["optimizer"])
    datamodule = PoseImageDataModule(data_config)
    if args.checkpoint is not None:
        module = PoseImageDistillLightningModule.load_from_checkpoint(
            args.checkpoint,
            model_config=model_config,
            loss_config=loss_config,
            optimization_config=optimization_config,
        )
    else:
        module = PoseImageDistillLightningModule(
            model_config=model_config,
            loss_config=loss_config,
            optimization_config=optimization_config,
        )
    trainer = L.Trainer(accelerator="auto", devices=1, logger=False)
    trainer.test(module, datamodule=datamodule)


if __name__ == "__main__":
    main()
