from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class FrozenSiglipTokenEncoderConfig:
    pretrained_model_name: str = "google/siglip-so400m-patch14-384"
    revision: str | None = None
    local_files_only: bool = False
    image_size: int = 384
    patch_size: int = 14
    token_dim: int = 1152
    num_tokens: int = 729
    adapter_source_layers: tuple[int, ...] = (18, 22, 26)
    trainable_top_layers: int = 0


class FrozenSiglipTokenEncoder(nn.Module):
    def __init__(self, config: FrozenSiglipTokenEncoderConfig) -> None:
        super().__init__()
        self.config = config
        from transformers import SiglipVisionModel

        load_kwargs: dict[str, Any] = {"local_files_only": config.local_files_only}
        if config.revision is not None:
            load_kwargs["revision"] = config.revision
        self.model = SiglipVisionModel.from_pretrained(config.pretrained_model_name, **load_kwargs)
        self._validate_model_config()
        self.model.requires_grad_(False)
        self._configure_trainable_layers()
        self.model.eval()

    @property
    def input_image_size(self) -> int:
        return self.config.image_size

    def train(self, mode: bool = True) -> FrozenSiglipTokenEncoder:
        if self.config.trainable_top_layers == 0:
            super().train(False)
            self.model.eval()
            return self
        super().train(mode)
        self.model.eval()
        if mode:
            layers = _resolve_siglip_encoder_layers(self.model)
            for layer in layers[-self.config.trainable_top_layers :]:
                layer.train(True)
            _resolve_siglip_post_layernorm(self.model).train(True)
        return self

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        output, _ = self.forward_with_sources(image)
        return output

    def forward_with_sources(self, image: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"SigLIP scene image must have shape [B, 3, H, W], got {tuple(image.shape)}")
        if tuple(image.shape[-2:]) != (self.config.image_size, self.config.image_size):
            raise ValueError(
                f"SigLIP scene image must be {self.config.image_size}x{self.config.image_size}, "
                f"got {tuple(image.shape[-2:])}"
            )
        gradient_context = nullcontext() if any(parameter.requires_grad for parameter in self.model.parameters()) else torch.no_grad()
        with gradient_context:
            outputs = self.model(
                pixel_values=image,
                output_hidden_states=True,
                return_dict=True,
            )
        final_tokens = outputs.last_hidden_state
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("SigLIP did not return hidden states")
        sources = tuple(hidden_states[layer_index + 1] for layer_index in self.config.adapter_source_layers)
        self._validate_tokens(final_tokens, label="final")
        for layer_index, source in zip(self.config.adapter_source_layers, sources, strict=True):
            self._validate_tokens(source, label=f"layer {layer_index}")
        return final_tokens, sources

    def _validate_model_config(self) -> None:
        model_config = self.model.config
        actual = {
            "image_size": _scalar_config_value(model_config.image_size),
            "patch_size": _scalar_config_value(model_config.patch_size),
            "token_dim": int(model_config.hidden_size),
        }
        expected = {
            "image_size": self.config.image_size,
            "patch_size": self.config.patch_size,
            "token_dim": self.config.token_dim,
        }
        if actual != expected:
            raise ValueError(f"SigLIP model config mismatch: expected {expected}, got {actual}")
        actual_tokens = (actual["image_size"] // actual["patch_size"]) ** 2
        if actual_tokens != self.config.num_tokens:
            raise ValueError(
                f"SigLIP token count mismatch: expected {self.config.num_tokens}, got {actual_tokens}"
            )
        num_layers = int(model_config.num_hidden_layers)
        if not self.config.adapter_source_layers:
            raise ValueError("adapter_source_layers must not be empty")
        invalid_layers = [index for index in self.config.adapter_source_layers if index < 0 or index >= num_layers]
        if invalid_layers:
            raise ValueError(
                f"adapter_source_layers must be in [0, {num_layers - 1}], got {invalid_layers}"
            )
        if self.config.trainable_top_layers < 0 or self.config.trainable_top_layers > num_layers:
            raise ValueError(
                f"trainable_top_layers must be in [0, {num_layers}], got {self.config.trainable_top_layers}"
            )

    def _configure_trainable_layers(self) -> None:
        if self.config.trainable_top_layers == 0:
            return
        layers = _resolve_siglip_encoder_layers(self.model)
        for layer in layers[-self.config.trainable_top_layers :]:
            layer.requires_grad_(True)
        post_layernorm = _resolve_siglip_post_layernorm(self.model)
        post_layernorm.requires_grad_(True)

    def _validate_tokens(self, tokens: torch.Tensor, *, label: str) -> None:
        expected_tail = (self.config.num_tokens, self.config.token_dim)
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != expected_tail:
            raise ValueError(
                f"SigLIP {label} tokens must have shape [B, {expected_tail[0]}, {expected_tail[1]}], "
                f"got {tuple(tokens.shape)}"
            )


@dataclass(slots=True)
class PoseDepthPatchEncoderConfig:
    input_image_size: int = 384
    in_channels: int = 2
    patch_size: int = 14
    token_dim: int = 1152
    bottleneck_dim: int = 256
    layers: int = 3
    dropout: float = 0.0
    num_tokens: int = 729


class _PoseTokenBlock(nn.Module):
    def __init__(self, token_dim: int, bottleneck_dim: int, dropout: float) -> None:
        super().__init__()
        self.spatial = nn.Conv2d(token_dim, token_dim, kernel_size=3, padding=1, groups=token_dim)
        self.norm = nn.LayerNorm(token_dim)
        self.mlp = nn.Sequential(
            nn.Linear(token_dim, bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, token_dim),
            nn.Dropout(dropout),
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        grid = grid + self.spatial(grid)
        tokens = grid.flatten(2).transpose(1, 2)
        tokens = tokens + self.mlp(self.norm(tokens))
        return tokens.transpose(1, 2).reshape_as(grid)


class PoseDepthPatchEncoder(nn.Module):
    def __init__(self, config: PoseDepthPatchEncoderConfig) -> None:
        super().__init__()
        self.config = config
        expected_tokens = (config.input_image_size // config.patch_size) ** 2
        if expected_tokens != config.num_tokens:
            raise ValueError(
                f"Pose-depth token count mismatch: expected {config.num_tokens}, generated {expected_tokens}"
            )
        self.patch_stem = nn.Conv2d(
            config.in_channels,
            config.token_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, config.num_tokens, config.token_dim))
        self.blocks = nn.ModuleList(
            _PoseTokenBlock(config.token_dim, config.bottleneck_dim, config.dropout)
            for _ in range(config.layers)
        )
        self.output_norm = nn.LayerNorm(config.token_dim)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    @property
    def input_image_size(self) -> int:
        return self.config.input_image_size

    def forward(self, pose_depth_image: torch.Tensor) -> torch.Tensor:
        expected_shape = (
            self.config.in_channels,
            self.config.input_image_size,
            self.config.input_image_size,
        )
        if pose_depth_image.ndim != 4 or tuple(pose_depth_image.shape[1:]) != expected_shape:
            raise ValueError(
                f"Pose-depth input must have shape [B, {expected_shape[0]}, {expected_shape[1]}, "
                f"{expected_shape[2]}], got {tuple(pose_depth_image.shape)}"
            )
        grid = self.patch_stem(pose_depth_image)
        tokens = grid.flatten(2).transpose(1, 2)
        if tokens.shape[1] != self.config.num_tokens:
            raise ValueError(f"Pose-depth encoder generated {tokens.shape[1]} tokens, expected {self.config.num_tokens}")
        grid = (tokens + self.position_embedding).transpose(1, 2).reshape_as(grid)
        for block in self.blocks:
            grid = block(grid)
        return self.output_norm(grid.flatten(2).transpose(1, 2))


@dataclass(slots=True)
class SiglipPoseResidualAdapterConfig:
    token_dim: int = 1152
    hidden_dim: int = 512
    layers: int = 3
    dropout: float = 0.0


class _AlignedResidualAdapter(nn.Module):
    def __init__(self, token_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.scene_norm = nn.LayerNorm(token_dim)
        self.pose_norm = nn.LayerNorm(token_dim)
        self.input_projection = nn.Sequential(
            nn.Linear(token_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual_output = nn.Linear(hidden_dim, token_dim)
        self.gate_output = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.residual_output.weight)
        nn.init.zeros_(self.residual_output.bias)
        nn.init.zeros_(self.gate_output.weight)
        nn.init.zeros_(self.gate_output.bias)

    def forward(self, scene_tokens: torch.Tensor, pose_tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(
            torch.cat([self.scene_norm(scene_tokens), self.pose_norm(pose_tokens)], dim=-1)
        )
        return torch.sigmoid(self.gate_output(hidden)) * self.residual_output(hidden)


class SiglipPoseResidualAdapterStack(nn.Module):
    def __init__(self, config: SiglipPoseResidualAdapterConfig) -> None:
        super().__init__()
        self.config = config
        self.adapters = nn.ModuleList(
            _AlignedResidualAdapter(config.token_dim, config.hidden_dim, config.dropout)
            for _ in range(config.layers)
        )

    def forward(
        self,
        scene_sources: Sequence[torch.Tensor],
        pose_tokens: torch.Tensor,
        *,
        spatial_gate: torch.Tensor,
    ) -> torch.Tensor:
        if len(scene_sources) != len(self.adapters):
            raise ValueError(
                f"Expected {len(self.adapters)} SigLIP source layers, got {len(scene_sources)}"
            )
        residual = torch.zeros_like(scene_sources[-1])
        for scene_source, adapter in zip(scene_sources, self.adapters, strict=True):
            if scene_source.shape != pose_tokens.shape:
                raise ValueError(
                    f"SigLIP source and pose token shapes must match, got {scene_source.shape} vs {pose_tokens.shape}"
                )
            residual = residual + adapter(scene_source + residual, pose_tokens)
        if spatial_gate.shape != residual.shape[:2] + (1,):
            raise ValueError(
                f"Spatial residual gate must have shape {residual.shape[:2] + (1,)}, got {tuple(spatial_gate.shape)}"
            )
        return spatial_gate * residual


def build_pose_spatial_gate(
    pose_depth_image: torch.Tensor,
    *,
    mask_channel: int,
    patch_size: int,
    grid_side: int,
    dilation_tokens: int,
    background_scale: float,
) -> torch.Tensor:
    if mask_channel < 0 or mask_channel >= pose_depth_image.shape[1]:
        raise ValueError(
            f"pose_mask_channel {mask_channel} is invalid for {pose_depth_image.shape[1]} pose-depth channels"
        )
    if not 0.0 <= background_scale <= 1.0:
        raise ValueError(f"residual_background_scale must be in [0, 1], got {background_scale}")
    covered_size = grid_side * patch_size
    mask = pose_depth_image[:, mask_channel : mask_channel + 1, :covered_size, :covered_size]
    occupancy = F.avg_pool2d(mask.float().clamp(0.0, 1.0), kernel_size=patch_size, stride=patch_size)
    if tuple(occupancy.shape[-2:]) != (grid_side, grid_side):
        raise ValueError(
            f"Pose mask produced grid {tuple(occupancy.shape[-2:])}, expected {(grid_side, grid_side)}"
        )
    if dilation_tokens > 0:
        kernel_size = dilation_tokens * 2 + 1
        occupancy = F.max_pool2d(occupancy, kernel_size=kernel_size, stride=1, padding=dilation_tokens)
    gate = background_scale + (1.0 - background_scale) * occupancy
    return gate.flatten(2).transpose(1, 2)


def _scalar_config_value(value: Any) -> int:
    if isinstance(value, (tuple, list)):
        if not value or any(int(item) != int(value[0]) for item in value):
            raise ValueError(f"Expected a scalar or equal spatial dimensions, got {value}")
        return int(value[0])
    return int(value)


def _resolve_siglip_encoder_layers(model: nn.Module) -> nn.ModuleList:
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        vision_model = getattr(model, "vision_model", None)
        encoder = getattr(vision_model, "encoder", None)
    layers = getattr(encoder, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise RuntimeError("Unsupported SigLIP layout: encoder.layers is unavailable")
    return layers


def _resolve_siglip_post_layernorm(model: nn.Module) -> nn.Module:
    post_layernorm = getattr(model, "post_layernorm", None)
    if post_layernorm is None:
        vision_model = getattr(model, "vision_model", None)
        post_layernorm = getattr(vision_model, "post_layernorm", None)
    if not isinstance(post_layernorm, nn.Module):
        raise RuntimeError("Unsupported SigLIP layout: post_layernorm is unavailable")
    return post_layernorm
