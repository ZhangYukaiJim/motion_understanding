from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(slots=True)
class LearnableQueryTokenDecoderConfig:
    token_dim: int = 768
    num_tokens: int = 196
    layers: int = 2
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    use_2d_query_pos: bool = True


class _DecoderLayer(nn.Module):
    def __init__(self, token_dim: int, num_heads: int, mlp_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(token_dim)
        self.cross_norm = nn.LayerNorm(token_dim)
        self.ffn_norm = nn.LayerNorm(token_dim)
        self.self_attn = nn.MultiheadAttention(token_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(token_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, token_dim),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        self_attended, _ = self.self_attn(self.self_norm(queries), self.self_norm(queries), self.self_norm(queries), need_weights=False)
        queries = queries + self_attended
        cross_query = self.cross_norm(queries)
        cross_attended, _ = self.cross_attn(cross_query, memory, memory, need_weights=False)
        queries = queries + cross_attended
        return queries + self.ffn(self.ffn_norm(queries))


class LearnableQueryTokenDecoder(nn.Module):
    def __init__(self, config: LearnableQueryTokenDecoderConfig) -> None:
        super().__init__()
        if config.token_dim % config.num_heads != 0:
            raise ValueError(
                f"token_dim must be divisible by query_num_heads, got {config.token_dim} and {config.num_heads}"
            )
        if config.use_2d_query_pos:
            side = int(round(config.num_tokens**0.5))
            if side * side != config.num_tokens:
                raise ValueError(f"num_tokens must be square when use_2d_query_pos is enabled, got {config.num_tokens}")
        self.config = config
        self.query_tokens = nn.Parameter(torch.zeros(1, config.num_tokens, config.token_dim))
        self.query_pos = (
            nn.Parameter(torch.zeros(1, config.num_tokens, config.token_dim)) if config.use_2d_query_pos else None
        )
        mlp_hidden_dim = max(int(round(config.token_dim * config.mlp_ratio)), config.token_dim)
        self.layers = nn.ModuleList(
            _DecoderLayer(config.token_dim, num_heads=config.num_heads, mlp_hidden_dim=mlp_hidden_dim, dropout=config.dropout)
            for _ in range(config.layers)
        )
        self.output_norm = nn.LayerNorm(config.token_dim)
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        if self.query_pos is not None:
            nn.init.trunc_normal_(self.query_pos, std=0.02)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        if memory.ndim != 3:
            raise ValueError(f"Decoder memory must have shape [B, N, D], got {tuple(memory.shape)}")
        batch_size = memory.shape[0]
        queries = self.query_tokens.expand(batch_size, -1, -1)
        if self.query_pos is not None:
            queries = queries + self.query_pos.expand(batch_size, -1, -1)
        for layer in self.layers:
            queries = layer(queries, memory)
        return self.output_norm(queries)
