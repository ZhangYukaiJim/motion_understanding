from __future__ import annotations

import torch
import pytest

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


def test_embedding_loss_foreground_weights_emphasize_selected_token():
    loss_fn = EmbeddingMatchLoss(EmbeddingMatchLossConfig(mse_weight=1.0, cosine_weight=0.0))
    student = torch.zeros(1, 2, 1)
    teacher = torch.tensor([[[1.0], [0.0]]])

    unweighted = loss_fn(student, teacher)["loss"]
    weighted = loss_fn(student, teacher, token_weights=torch.tensor([[3.0, 1.0]]))["loss"]

    assert torch.isclose(unweighted, torch.tensor(0.5))
    assert torch.isclose(weighted, torch.tensor(0.75))


@pytest.mark.parametrize(
    "weights,match",
    [
        (torch.ones(2), "shape"),
        (torch.tensor([[1.0, -1.0]]), "non-negative"),
        (torch.zeros(1, 2), "positive total"),
        (torch.tensor([[1.0, float("nan")]]), "finite"),
    ],
)
def test_embedding_loss_rejects_invalid_token_weights(weights: torch.Tensor, match: str):
    loss_fn = EmbeddingMatchLoss(EmbeddingMatchLossConfig(mse_weight=1.0, cosine_weight=0.0))
    with pytest.raises(ValueError, match=match):
        loss_fn(torch.zeros(1, 2, 1), torch.ones(1, 2, 1), token_weights=weights)
