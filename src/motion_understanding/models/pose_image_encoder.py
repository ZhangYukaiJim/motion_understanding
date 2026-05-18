from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from .components import (
    PoseEncoder,
    PoseEncoderConfig,
    SceneImageEncoder,
    SceneImageEncoderConfig,
    TokenFusion,
    TokenFusionConfig,
)


@dataclass(slots=True)
class PoseImageEncoderConfig:
    name: str = "pose_image_encoder_mlp"
    pose_input_dim: int = 204
    pose_hidden_dim: int = 512
    pose_layers: int = 2
    pose_dropout: float = 0.1
    image_backbone_name: str = "vit_small_patch16_224"
    image_backbone_pretrained: bool = False
    token_dim: int = 768
    num_tokens: int = 196
    fusion_hidden_dim: int = 768
    teacher: dict[str, Any] = field(default_factory=dict)


class PoseImageEncoder(nn.Module):
    def __init__(self, config: PoseImageEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.pose_encoder = PoseEncoder(
            PoseEncoderConfig(
                input_dim=config.pose_input_dim,
                hidden_dim=config.pose_hidden_dim,
                token_dim=config.token_dim,
                num_tokens=config.num_tokens,
                layers=config.pose_layers,
                dropout=config.pose_dropout,
            )
        )
        self.image_encoder = SceneImageEncoder(
            SceneImageEncoderConfig(
                backbone_name=config.image_backbone_name,
                pretrained=config.image_backbone_pretrained,
                token_dim=config.token_dim,
                num_tokens=config.num_tokens,
            )
        )
        self.fusion = TokenFusion(
            TokenFusionConfig(token_dim=config.token_dim, hidden_dim=config.fusion_hidden_dim)
        )

    def forward(self, scene_image: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        image_tokens = self.image_encoder(scene_image)
        pose_tokens = self.pose_encoder(pose)
        return self.fusion(image_tokens, pose_tokens)
