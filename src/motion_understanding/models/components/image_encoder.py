from __future__ import annotations

from dataclasses import dataclass

import timm
import torch
from torch import nn


@dataclass(slots=True)
class SceneImageEncoderConfig:
    backbone_name: str = "vit_small_patch16_224"
    pretrained: bool = False
    token_dim: int = 768
    num_tokens: int = 196


class SceneImageEncoder(nn.Module):
    def __init__(self, config: SceneImageEncoderConfig) -> None:
        super().__init__()
        self.config = config
        try:
            self.backbone = timm.create_model(
                config.backbone_name,
                pretrained=config.pretrained,
                num_classes=0,
            )
        except Exception:
            self.backbone = timm.create_model(
                config.backbone_name,
                pretrained=False,
                num_classes=0,
            )
        feature_dim = int(getattr(self.backbone, "num_features", config.token_dim))
        self.proj = nn.Linear(feature_dim, config.token_dim)
        self.token_bias = nn.Parameter(torch.zeros(1, config.num_tokens, config.token_dim))

    @property
    def input_image_size(self) -> int:
        patch_embed = getattr(self.backbone, "patch_embed", None)
        if patch_embed is not None and hasattr(patch_embed, "img_size"):
            image_size = patch_embed.img_size
            if isinstance(image_size, tuple):
                return int(image_size[0])
            return int(image_size)
        image_size = getattr(self.backbone, "img_size", None)
        if isinstance(image_size, tuple):
            return int(image_size[0])
        if image_size is not None:
            return int(image_size)
        backbone_name = str(self.config.backbone_name)
        size_suffix = backbone_name.rsplit("_", maxsplit=1)[-1]
        return int(size_suffix) if size_suffix.isdigit() else 224

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.backbone(image)
        if features.ndim == 4:
            features = features.mean(dim=(-2, -1))
        if features.ndim == 3:
            features = features.mean(dim=1)
        pooled = self.proj(features).unsqueeze(1)
        return pooled + self.token_bias
