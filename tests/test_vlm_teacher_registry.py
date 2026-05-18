from __future__ import annotations

import torch

from motion_understanding.models import build_teacher


def test_teacher_registry_returns_token_tensor():
    teacher = build_teacher(
        {
            "name": "siglip",
            "pretrained_model_name": "missing-local-model",
            "image_size": 32,
            "token_dim": 24,
            "num_tokens": 16,
            "allow_random_fallback": True,
        }
    )
    image = torch.randn(2, 3, 32, 32)
    tokens = teacher.encode_image(image)
    assert tokens.shape == (2, 16, 24)
