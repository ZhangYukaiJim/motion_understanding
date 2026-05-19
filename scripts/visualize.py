#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule
from motion_understanding.lightning import PoseImageDistillLightningModule, PoseImageOptimizationConfig
from motion_understanding.losses import EmbeddingMatchLossConfig
from motion_understanding.visualization import project_embeddings_pca
from motion_understanding.utils import load_experiment_config
from train import build_data_config, build_model_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project student embeddings with PCA")
    parser.add_argument("--config", type=str, default="configs/experiment/pose_image_distillation_v1.yaml")
    parser.add_argument("--max-batches", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = load_experiment_config(args.config)
    data_config = build_data_config(experiment["data"], argparse.Namespace(manifest_path=None, seed=None))
    model_config = build_model_config(experiment["model"])
    module = PoseImageDistillLightningModule(
        model_config=model_config,
        loss_config=EmbeddingMatchLossConfig(**experiment["loss"]),
        optimization_config=PoseImageOptimizationConfig(**experiment["optimizer"]),
    )
    module.eval()
    datamodule = PoseImageDataModule(data_config)
    datamodule.setup("predict")
    embeddings = []
    metas = []
    for batch_index, batch in enumerate(datamodule.predict_dataloader()):
        if batch_index >= args.max_batches:
            break
        with torch.no_grad():
            tokens = module.student(
                batch["scene_image"],
                pose=batch.get("pose"),
                pose_depth_image=batch.get("pose_depth_image"),
            )
        embeddings.append(tokens.mean(dim=1).cpu().numpy())
        metas.extend(batch["meta"])
    projected = project_embeddings_pca(np.concatenate(embeddings, axis=0), n_components=2)
    print(json.dumps({"num_samples": len(metas), "pca_shape": list(projected.shape)}, indent=2))


if __name__ == "__main__":
    main()
