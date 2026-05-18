from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(slots=True)
class TokenFusionConfig:
    token_dim: int = 768
    hidden_dim: int = 768


class TokenFusion(nn.Module):
    def __init__(self, config: TokenFusionConfig) -> None:
        super().__init__()
        self.config = config
        self.fuse = nn.Sequential(
            nn.LayerNorm(config.token_dim * 2),
            nn.Linear(config.token_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.token_dim),
        )

    def forward(self, image_tokens: torch.Tensor, pose_tokens: torch.Tensor) -> torch.Tensor:
        if image_tokens.shape != pose_tokens.shape:
            raise ValueError(
                f"image_tokens and pose_tokens must match, got {image_tokens.shape} vs {pose_tokens.shape}"
            )
        return self.fuse(torch.cat([image_tokens, pose_tokens], dim=-1))
