from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(slots=True)
class TokenFusionConfig:
    token_dim: int = 768
    hidden_dim: int = 768


@dataclass(slots=True)
class AlignedGatedTokenFusionConfig:
    token_dim: int = 768
    hidden_dim: int = 768
    dropout: float = 0.1


@dataclass(slots=True)
class CrossAttentionTokenFusionConfig:
    token_dim: int = 768
    hidden_dim: int = 768
    layers: int = 2
    num_heads: int = 8
    dropout: float = 0.1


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


class AlignedGatedTokenFusion(nn.Module):
    def __init__(self, config: AlignedGatedTokenFusionConfig) -> None:
        super().__init__()
        self.config = config
        self.gate = nn.Sequential(
            nn.LayerNorm(config.token_dim * 2),
            nn.Linear(config.token_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.token_dim),
        )
        self.output_norm = nn.LayerNorm(config.token_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(config.token_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.token_dim),
        )

    def forward(self, rgb_tokens: torch.Tensor, pose_tokens: torch.Tensor) -> torch.Tensor:
        _require_matching_tokens(rgb_tokens, pose_tokens)
        gate = torch.sigmoid(self.gate(torch.cat([rgb_tokens, pose_tokens], dim=-1)))
        fused = self.output_norm(rgb_tokens + gate * pose_tokens)
        return fused + self.output_mlp(fused)


class _CrossAttentionInteraction(nn.Module):
    def __init__(self, token_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.rgb_norm = nn.LayerNorm(token_dim)
        self.pose_norm = nn.LayerNorm(token_dim)
        self.rgb_attn = nn.MultiheadAttention(token_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.pose_attn = nn.MultiheadAttention(token_dim, num_heads=num_heads, dropout=dropout, batch_first=True)

    def forward(self, rgb_tokens: torch.Tensor, pose_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_query = self.rgb_norm(rgb_tokens)
        pose_query = self.pose_norm(pose_tokens)
        rgb_update, _ = self.rgb_attn(rgb_query, pose_query, pose_query, need_weights=False)
        pose_update, _ = self.pose_attn(pose_query, rgb_query, rgb_query, need_weights=False)
        return rgb_tokens + rgb_update, pose_tokens + pose_update


class CrossAttentionTokenFusion(nn.Module):
    def __init__(self, config: CrossAttentionTokenFusionConfig) -> None:
        super().__init__()
        if config.token_dim % config.num_heads != 0:
            raise ValueError(
                f"token_dim must be divisible by fusion_num_heads, got {config.token_dim} and {config.num_heads}"
            )
        self.config = config
        self.layers = nn.ModuleList(
            _CrossAttentionInteraction(config.token_dim, num_heads=config.num_heads, dropout=config.dropout)
            for _ in range(config.layers)
        )
        self.fusion_norm = nn.LayerNorm(config.token_dim * 2)
        self.fusion_proj = nn.Sequential(
            nn.Linear(config.token_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.token_dim),
        )
        self.output_norm = nn.LayerNorm(config.token_dim)
        self.output_mlp = nn.Sequential(
            nn.Linear(config.token_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.token_dim),
        )

    def forward(self, rgb_tokens: torch.Tensor, pose_tokens: torch.Tensor) -> torch.Tensor:
        _require_matching_tokens(rgb_tokens, pose_tokens)
        for layer in self.layers:
            rgb_tokens, pose_tokens = layer(rgb_tokens, pose_tokens)
        fused = self.fusion_proj(self.fusion_norm(torch.cat([rgb_tokens, pose_tokens], dim=-1)))
        normalized = self.output_norm(fused)
        return normalized + self.output_mlp(normalized)


def _require_matching_tokens(rgb_tokens: torch.Tensor, pose_tokens: torch.Tensor) -> None:
    if rgb_tokens.shape != pose_tokens.shape:
        raise ValueError(f"rgb_tokens and pose_tokens must match, got {rgb_tokens.shape} vs {pose_tokens.shape}")
