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

from motion_understanding.inference import swap_vlm_vision_tower
from motion_understanding.lightning import PoseImageDistillLightningModule, PoseImageOptimizationConfig
from motion_understanding.losses import EmbeddingMatchLossConfig
from motion_understanding.models import PoseImageEncoderConfig
from motion_understanding.data import load_pose_depth_tensors
from motion_understanding.utils import load_experiment_config, load_rgb_image
from motion_understanding.data.transforms import build_image_transform
from train import build_model_config


class MinimalHost(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = torch.nn.Identity()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run student prediction and demonstrate vision-tower swapping")
    parser.add_argument("--config", type=str, default="configs/experiment/pose_image_distillation_v1.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--scene-image", type=str, required=True)
    parser.add_argument("--pose-npz", type=str, required=True)
    parser.add_argument("--depth-npz", type=str, default=None)
    parser.add_argument("--depth-max-meters", type=float, default=10.0)
    parser.add_argument("--person-index", type=int, default=0)
    parser.add_argument("--pose-key", type=str, default="mhr_model_params")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment = load_experiment_config(args.config)
    model_config: PoseImageEncoderConfig = build_model_config(experiment["model"])
    loss_config = EmbeddingMatchLossConfig(**experiment["loss"])
    optimization_config = PoseImageOptimizationConfig(**experiment["optimizer"])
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
    module.eval()

    transform = build_image_transform(module.student.image_encoder.input_image_size)
    scene_tensor = transform(load_rgb_image(args.scene_image)).unsqueeze(0)
    with np.load(Path(args.pose_npz).expanduser().resolve(), allow_pickle=False) as pose_npz:
        pose = torch.from_numpy(np.asarray(pose_npz[args.pose_key][args.person_index], dtype=np.float32).reshape(1, -1))
    pose_depth_image = None
    if module.student.requires_pose_depth:
        if args.depth_npz is None:
            raise ValueError("The selected student model requires --depth-npz")
        depth_image_size = int(
            getattr(module.student.pose_depth_encoder, "input_image_size", module.student.image_encoder.input_image_size)
        )
        pose_depth_image = load_pose_depth_tensors(
            args.depth_npz,
            image_size=depth_image_size,
            depth_max_meters=args.depth_max_meters,
        )["pose_depth_image"].unsqueeze(0)

    host = MinimalHost()
    swap_vlm_vision_tower(host, module.student)
    with torch.no_grad():
        outputs = host.vision_model(pixel_values=scene_tensor, pose=pose, pose_depth_image=pose_depth_image)
    print(
        json.dumps(
            {
                "last_hidden_state_shape": list(outputs.last_hidden_state.shape),
                "pooler_output_shape": list(outputs.pooler_output.shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
