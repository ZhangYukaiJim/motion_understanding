from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(slots=True)
class PoseEncoderConfig:
    input_dim: int = 204
    hidden_dim: int = 512
    token_dim: int = 768
    num_tokens: int = 196
    layers: int = 2
    dropout: float = 0.1


class PoseEncoder(nn.Module):
    def __init__(self, config: PoseEncoderConfig) -> None:
        super().__init__()
        self.config = config
        blocks: list[nn.Module] = []
        in_dim = config.input_dim
        for _ in range(config.layers):
            blocks.extend(
                [
                    nn.Linear(in_dim, config.hidden_dim),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                ]
            )
            in_dim = config.hidden_dim
        self.backbone = nn.Sequential(*blocks)
        self.to_token = nn.Linear(in_dim, config.token_dim)
        self.token_bias = nn.Parameter(torch.zeros(1, config.num_tokens, config.token_dim))

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        latent = self.backbone(pose)
        token = self.to_token(latent).unsqueeze(1)
        return token + self.token_bias
