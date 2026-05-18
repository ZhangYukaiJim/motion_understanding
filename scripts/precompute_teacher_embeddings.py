#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from motion_understanding.data import PoseImageDataModule
from motion_understanding.models import build_teacher
from motion_understanding.utils import load_experiment_config
from train import build_data_config, build_model_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute teacher embeddings for a configured dataset split")
    parser.add_argument("--config", type=str, default="configs/experiment/pose_image_distillation_v1.yaml")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--split", type=str, choices=("train", "val", "test"), default="train")
    parser.add_argument("--max-batches", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = load_experiment_config(args.config)
    data_config = build_data_config(experiment["data"], argparse.Namespace(manifest_path=None, seed=None))
    model_config = build_model_config(experiment["model"])
    teacher = build_teacher(model_config.teacher or None)
    teacher.eval()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    datamodule = PoseImageDataModule(data_config)
    datamodule.setup(None)
    loader = {
        "train": datamodule.train_dataloader(),
        "val": datamodule.val_dataloader(),
        "test": datamodule.test_dataloader(),
    }[args.split]

    sample_index = 0
    for batch_index, batch in enumerate(loader):
        if batch_index >= args.max_batches:
            break
        with torch.no_grad():
            tokens = teacher.encode_image(batch["teacher_image"]).cpu().numpy()
        for row_index, meta in enumerate(batch["meta"]):
            target_path = output_dir / f"{sample_index:06d}.npz"
            np.savez_compressed(target_path, tokens=tokens[row_index], meta=str(meta))
            sample_index += 1


if __name__ == "__main__":
    main()
