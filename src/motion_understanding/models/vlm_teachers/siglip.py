from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .base import BaseVisionTeacher, FrozenRandomVisionTeacher, VisionTeacherConfig


class SiglipVisionTeacher(BaseVisionTeacher):
    def __init__(self, config: VisionTeacherConfig, *, pretrained_model_name: str) -> None:
        super().__init__(config)
        self.pretrained_model_name = pretrained_model_name
        self.model: nn.Module | None = None
        self.fallback: FrozenRandomVisionTeacher | None = None
        try:
            from transformers import SiglipVisionModel

            self.model = SiglipVisionModel.from_pretrained(pretrained_model_name)
            for parameter in self.model.parameters():
                parameter.requires_grad = False
            self.model.eval()
        except Exception:
            if not config.allow_random_fallback:
                raise
            self.fallback = FrozenRandomVisionTeacher(config)

    def encode_image(self, image: Any):
        if self.model is None:
            if self.fallback is None:
                raise RuntimeError("SigLIP teacher is unavailable and no fallback was configured")
            return self.fallback.encode_image(image)
        parameter = next(self.model.parameters())
        pixels = self._to_batched_tensor(image).to(device=parameter.device, dtype=parameter.dtype)
        with torch.no_grad():
            outputs = self.model(pixel_values=pixels)
        return outputs.last_hidden_state
