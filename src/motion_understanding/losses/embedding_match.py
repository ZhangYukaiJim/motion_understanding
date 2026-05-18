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


class EmbeddingMatchLoss(nn.Module):
    def __init__(self, config: EmbeddingMatchLossConfig) -> None:
        super().__init__()
        self.config = config

    def forward(self, student_tokens: torch.Tensor, teacher_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        if student_tokens.shape != teacher_tokens.shape:
            raise ValueError(
                f"Student/teacher token shapes must match, got {student_tokens.shape} vs {teacher_tokens.shape}"
            )
        flat_student = student_tokens.flatten(start_dim=1)
        flat_teacher = teacher_tokens.flatten(start_dim=1)
        loss = torch.zeros((), device=student_tokens.device, dtype=student_tokens.dtype)
        metrics: dict[str, torch.Tensor] = {}
        if self.config.mse_weight:
            mse = F.mse_loss(student_tokens, teacher_tokens)
            metrics["mse"] = mse
            loss = loss + mse * self.config.mse_weight
        if self.config.cosine_weight:
            cosine = 1.0 - F.cosine_similarity(flat_student, flat_teacher, dim=-1).mean()
            metrics["cosine_distance"] = cosine
            loss = loss + cosine * self.config.cosine_weight
        if self.config.smooth_l1_weight:
            smooth_l1 = F.smooth_l1_loss(student_tokens, teacher_tokens)
            metrics["smooth_l1"] = smooth_l1
            loss = loss + smooth_l1 * self.config.smooth_l1_weight
        metrics["loss"] = loss
        return metrics
