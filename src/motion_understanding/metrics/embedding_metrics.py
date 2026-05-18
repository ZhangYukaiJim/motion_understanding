from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_embedding_metrics(student_tokens: torch.Tensor, teacher_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    if student_tokens.shape != teacher_tokens.shape:
        raise ValueError(
            f"Metric inputs must match, got {student_tokens.shape} vs {teacher_tokens.shape}"
        )
    flat_student = student_tokens.flatten(start_dim=1)
    flat_teacher = teacher_tokens.flatten(start_dim=1)
    cosine_similarity = F.cosine_similarity(flat_student, flat_teacher, dim=-1).mean()
    mse = F.mse_loss(student_tokens, teacher_tokens)
    mae = F.l1_loss(student_tokens, teacher_tokens)
    return {
        "cosine_similarity": cosine_similarity,
        "mse": mse,
        "mae": mae,
    }
