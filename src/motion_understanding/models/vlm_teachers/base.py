from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from torch import nn
from torchvision.transforms.functional import to_tensor


@dataclass(slots=True)
class VisionTeacherConfig:
    name: str = "random"
    image_size: int = 224
    token_dim: int = 768
    num_tokens: int = 196
    allow_random_fallback: bool = False


class BaseVisionTeacher(nn.Module, ABC):
    def __init__(self, config: VisionTeacherConfig) -> None:
        super().__init__()
        self.config = config

    def _to_batched_tensor(self, image: Any) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            if image.ndim == 3:
                return image.unsqueeze(0)
            if image.ndim == 4:
                return image
            raise ValueError(f"Unsupported tensor image shape: {tuple(image.shape)}")
        if isinstance(image, Image.Image):
            return to_tensor(image).unsqueeze(0)
        if isinstance(image, list) and image and isinstance(image[0], Image.Image):
            return torch.stack([to_tensor(item) for item in image], dim=0)
        raise TypeError(f"Unsupported image type for teacher encode_image: {type(image)!r}")

    def _infer_device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @abstractmethod
    def encode_image(self, image: Any) -> torch.Tensor:
        raise NotImplementedError


class FrozenRandomVisionTeacher(BaseVisionTeacher):
    def __init__(self, config: VisionTeacherConfig | None = None) -> None:
        super().__init__(config or VisionTeacherConfig())
        side = int(round(self.config.num_tokens ** 0.5))
        if side * side != self.config.num_tokens:
            raise ValueError(f"num_tokens must be a square for fallback teacher, got {self.config.num_tokens}")
        self.project = nn.Conv2d(3, self.config.token_dim, kernel_size=1, bias=False)
        for parameter in self.parameters():
            parameter.requires_grad = False
        self.eval()

    def encode_image(self, image: Any) -> torch.Tensor:
        pixels = self._to_batched_tensor(image).float().to(self._infer_device())
        side = int(round(self.config.num_tokens ** 0.5))
        pooled = torch.nn.functional.adaptive_avg_pool2d(pixels, (side, side))
        tokens = self.project(pooled).flatten(2).transpose(1, 2)
        return tokens
