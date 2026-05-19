from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import timm
import torch
from torch import nn


@dataclass(slots=True)
class SceneImageEncoderConfig:
    backbone_name: str = "vit_small_patch16_224"
    pretrained: bool = False
    token_dim: int = 768
    num_tokens: int = 196


@dataclass(slots=True)
class TimmTokenImageEncoderConfig:
    backbone_name: str = "vit_small_patch16_224"
    pretrained: bool = False
    in_chans: int = 3
    token_dim: int = 768
    freeze_backbone: bool = False
    drop_prefix_tokens: bool = True


class SceneImageEncoder(nn.Module):
    def __init__(self, config: SceneImageEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = timm.create_model(
            config.backbone_name,
            pretrained=config.pretrained,
            num_classes=0,
        )
        feature_dim = int(getattr(self.backbone, "num_features", config.token_dim))
        self.proj = nn.Linear(feature_dim, config.token_dim)
        self.token_bias = nn.Parameter(torch.zeros(1, config.num_tokens, config.token_dim))

    @property
    def input_image_size(self) -> int:
        return _resolve_input_image_size(self.backbone, backbone_name=self.config.backbone_name)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.backbone(image)
        if features.ndim == 4:
            features = features.mean(dim=(-2, -1))
        if features.ndim == 3:
            features = features.mean(dim=1)
        pooled = self.proj(features).unsqueeze(1)
        return pooled + self.token_bias


class TimmTokenImageEncoder(nn.Module):
    def __init__(self, config: TimmTokenImageEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = timm.create_model(
            config.backbone_name,
            pretrained=config.pretrained,
            num_classes=0,
            in_chans=config.in_chans,
        )
        if config.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
        feature_dim = int(getattr(self.backbone, "num_features", config.token_dim))
        self.proj = nn.Linear(feature_dim, config.token_dim)

    @property
    def input_image_size(self) -> int:
        return _resolve_input_image_size(self.backbone, backbone_name=self.config.backbone_name)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self._forward_features(image)
        tokens = self._to_tokens(features)
        if tokens.ndim != 3:
            raise ValueError(f"Token image encoder expected [B, N, C] tokens, got {tuple(tokens.shape)}")
        return self.proj(tokens)

    def _forward_features(self, image: torch.Tensor) -> Any:
        if hasattr(self.backbone, "forward_features"):
            return self.backbone.forward_features(image)
        return self.backbone(image)

    def _to_tokens(self, features: Any) -> torch.Tensor:
        tensor = _extract_feature_tensor(features)
        if tensor.ndim == 4:
            batch_size, channels, height, width = tensor.shape
            return tensor.reshape(batch_size, channels, height * width).transpose(1, 2).contiguous()
        if tensor.ndim == 3:
            token_count = tensor.shape[1]
            if _is_square_token_count(token_count):
                return tensor
            if self.config.drop_prefix_tokens and token_count > 1 and _is_square_token_count(token_count - 1):
                return tensor[:, 1:, :]
            raise ValueError(
                f"Could not infer a square spatial token grid from {token_count} tokens returned by {self.config.backbone_name}"
            )
        if tensor.ndim == 2:
            raise ValueError(
                f"Backbone {self.config.backbone_name} returned pooled features {tuple(tensor.shape)}; spatial tokens are required"
            )
        raise ValueError(f"Unsupported feature shape from {self.config.backbone_name}: {tuple(tensor.shape)}")


def _extract_feature_tensor(features: Any) -> torch.Tensor:
    if isinstance(features, torch.Tensor):
        return features
    if isinstance(features, (list, tuple)) and features:
        candidate = features[0]
        if isinstance(candidate, torch.Tensor):
            return candidate
    if isinstance(features, dict):
        for key in ("x", "last_hidden_state", "features"):
            candidate = features.get(key)
            if isinstance(candidate, torch.Tensor):
                return candidate
    raise TypeError(f"Unsupported backbone feature output type: {type(features)!r}")


def _resolve_input_image_size(backbone: nn.Module, *, backbone_name: str) -> int:
    patch_embed = getattr(backbone, "patch_embed", None)
    if patch_embed is not None and hasattr(patch_embed, "img_size"):
        image_size = patch_embed.img_size
        if isinstance(image_size, tuple):
            return int(image_size[0])
        return int(image_size)
    image_size = getattr(backbone, "img_size", None)
    if isinstance(image_size, tuple):
        return int(image_size[0])
    if image_size is not None:
        return int(image_size)
    size_suffix = str(backbone_name).rsplit("_", maxsplit=1)[-1]
    return int(size_suffix) if size_suffix.isdigit() else 224


def _is_square_token_count(token_count: int) -> bool:
    side = int(round(token_count**0.5))
    return side * side == token_count
