from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class EmbeddingMatchLossConfig:
    name: str = "embedding_match"
    mse_weight: float = 1.0
    cosine_weight: float = 0.0
    smooth_l1_weight: float = 0.0
    foreground_boost: float = 0.0
    foreground_mask_key: str = "depth_mask"
    foreground_patch_size: int | None = None


class EmbeddingMatchLoss(nn.Module):
    def __init__(self, config: EmbeddingMatchLossConfig) -> None:
        super().__init__()
        self.config = config

    def forward(
        self,
        student_tokens: torch.Tensor,
        teacher_tokens: torch.Tensor,
        *,
        token_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if student_tokens.shape != teacher_tokens.shape:
            raise ValueError(
                f"Student/teacher token shapes must match, got {student_tokens.shape} vs {teacher_tokens.shape}"
            )
        flat_student = student_tokens.flatten(start_dim=1)
        flat_teacher = teacher_tokens.flatten(start_dim=1)
        loss = torch.zeros((), device=student_tokens.device, dtype=student_tokens.dtype)
        metrics: dict[str, torch.Tensor] = {}
        if self.config.mse_weight:
            mse = _weighted_token_mean(
                (student_tokens - teacher_tokens).square().mean(dim=-1),
                token_weights,
            )
            metrics["mse"] = mse
            loss = loss + mse * self.config.mse_weight
        if self.config.cosine_weight:
            cosine = 1.0 - F.cosine_similarity(flat_student, flat_teacher, dim=-1).mean()
            metrics["cosine_distance"] = cosine
            loss = loss + cosine * self.config.cosine_weight
        if self.config.smooth_l1_weight:
            smooth_l1 = _weighted_token_mean(
                F.smooth_l1_loss(student_tokens, teacher_tokens, reduction="none").mean(dim=-1),
                token_weights,
            )
            metrics["smooth_l1"] = smooth_l1
            loss = loss + smooth_l1 * self.config.smooth_l1_weight
        metrics["loss"] = loss
        return metrics


def _weighted_token_mean(token_values: torch.Tensor, token_weights: torch.Tensor | None) -> torch.Tensor:
    if token_weights is None:
        return token_values.mean()
    if token_weights.ndim == 3 and token_weights.shape[-1] == 1:
        token_weights = token_weights.squeeze(-1)
    if token_weights.shape != token_values.shape:
        raise ValueError(
            f"token_weights must have shape {tuple(token_values.shape)}, got {tuple(token_weights.shape)}"
        )
    if not torch.isfinite(token_weights).all():
        raise ValueError("token_weights must be finite")
    if torch.any(token_weights < 0):
        raise ValueError("token_weights must be non-negative")
    denominators = token_weights.sum(dim=1)
    if torch.any(denominators <= 0):
        raise ValueError("token_weights must have positive total weight for every sample")
    return ((token_values * token_weights).sum(dim=1) / denominators).mean()
