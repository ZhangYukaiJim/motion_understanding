from __future__ import annotations

import torch

from motion_understanding.losses import EmbeddingMatchLoss, EmbeddingMatchLossConfig


def test_embedding_loss_zero_when_equal():
    loss_fn = EmbeddingMatchLoss(EmbeddingMatchLossConfig(mse_weight=1.0, cosine_weight=0.0))
    tensor = torch.ones(2, 4, 8)
    metrics = loss_fn(tensor, tensor)
    assert torch.isclose(metrics["loss"], torch.tensor(0.0))


def test_embedding_loss_positive_when_different():
    loss_fn = EmbeddingMatchLoss(EmbeddingMatchLossConfig(mse_weight=1.0, cosine_weight=0.0))
    student = torch.zeros(2, 4, 8)
    teacher = torch.ones(2, 4, 8)
    metrics = loss_fn(student, teacher)
    assert metrics["loss"] > 0
