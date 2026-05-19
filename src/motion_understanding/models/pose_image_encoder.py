from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from .components import (
    AlignedGatedTokenFusion,
    AlignedGatedTokenFusionConfig,
    CrossAttentionTokenFusion,
    CrossAttentionTokenFusionConfig,
    LearnableQueryTokenDecoder,
    LearnableQueryTokenDecoderConfig,
    PoseEncoder,
    PoseEncoderConfig,
    SceneImageEncoder,
    SceneImageEncoderConfig,
    TimmTokenImageEncoder,
    TimmTokenImageEncoderConfig,
    TokenFusion,
    TokenFusionConfig,
)


@dataclass(slots=True)
class PoseImageEncoderConfig:
    name: str = "pose_image_encoder_mlp"
    architecture: str = "vector_mlp"
    pose_input_type: str = "vector"
    pose_input_dim: int = 204
    pose_hidden_dim: int = 512
    pose_layers: int = 2
    pose_dropout: float = 0.1
    image_backbone_name: str = "vit_small_patch16_224"
    image_backbone_pretrained: bool = False
    image_freeze_backbone: bool = False
    pose_depth_backbone_name: str = "vit_small_patch16_224"
    pose_depth_backbone_pretrained: bool = False
    pose_depth_freeze_backbone: bool = False
    pose_depth_in_chans: int = 2
    token_dim: int = 768
    num_tokens: int = 196
    fusion_type: str = "mlp"
    fusion_hidden_dim: int = 768
    fusion_layers: int = 2
    fusion_num_heads: int = 8
    fusion_dropout: float = 0.1
    decoder_layers: int = 2
    query_num_heads: int = 8
    query_mlp_ratio: float = 4.0
    query_dropout: float = 0.1
    use_2d_query_pos: bool = True
    teacher: dict[str, Any] = field(default_factory=dict)


class PoseImageEncoder(nn.Module):
    def __init__(self, config: PoseImageEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.pose_encoder: nn.Module | None = None
        self.pose_depth_encoder: nn.Module | None = None
        self.decoder: nn.Module | None = None
        if config.architecture == "vector_mlp":
            self.image_encoder = SceneImageEncoder(
                SceneImageEncoderConfig(
                    backbone_name=config.image_backbone_name,
                    pretrained=config.image_backbone_pretrained,
                    token_dim=config.token_dim,
                    num_tokens=config.num_tokens,
                )
            )
            self.pose_encoder = PoseEncoder(
                PoseEncoderConfig(
                    input_dim=config.pose_input_dim,
                    hidden_dim=config.pose_hidden_dim,
                    token_dim=config.token_dim,
                    num_tokens=config.num_tokens,
                    layers=config.pose_layers,
                    dropout=config.pose_dropout,
                )
            )
            self.fusion = TokenFusion(
                TokenFusionConfig(token_dim=config.token_dim, hidden_dim=config.fusion_hidden_dim)
            )
            return
        if config.architecture not in {
            "pose_depth_gated_query_decoder",
            "pose_depth_cross_attention_query_decoder",
        }:
            raise KeyError(f"Unsupported student architecture: {config.architecture!r}")
        self.image_encoder = TimmTokenImageEncoder(
            TimmTokenImageEncoderConfig(
                backbone_name=config.image_backbone_name,
                pretrained=config.image_backbone_pretrained,
                in_chans=3,
                token_dim=config.token_dim,
                freeze_backbone=config.image_freeze_backbone,
            )
        )
        self.pose_depth_encoder = TimmTokenImageEncoder(
            TimmTokenImageEncoderConfig(
                backbone_name=config.pose_depth_backbone_name,
                pretrained=config.pose_depth_backbone_pretrained,
                in_chans=config.pose_depth_in_chans,
                token_dim=config.token_dim,
                freeze_backbone=config.pose_depth_freeze_backbone,
            )
        )
        if config.fusion_type == "aligned_gated":
            self.fusion = AlignedGatedTokenFusion(
                AlignedGatedTokenFusionConfig(
                    token_dim=config.token_dim,
                    hidden_dim=config.fusion_hidden_dim,
                    dropout=config.fusion_dropout,
                )
            )
        elif config.fusion_type == "cross_attention":
            self.fusion = CrossAttentionTokenFusion(
                CrossAttentionTokenFusionConfig(
                    token_dim=config.token_dim,
                    hidden_dim=config.fusion_hidden_dim,
                    layers=config.fusion_layers,
                    num_heads=config.fusion_num_heads,
                    dropout=config.fusion_dropout,
                )
            )
        else:
            raise KeyError(f"Unsupported fusion_type: {config.fusion_type!r}")
        self.decoder = LearnableQueryTokenDecoder(
            LearnableQueryTokenDecoderConfig(
                token_dim=config.token_dim,
                num_tokens=config.num_tokens,
                layers=config.decoder_layers,
                num_heads=config.query_num_heads,
                mlp_ratio=config.query_mlp_ratio,
                dropout=config.query_dropout,
                use_2d_query_pos=config.use_2d_query_pos,
            )
        )

    @property
    def requires_pose_depth(self) -> bool:
        return self.config.pose_input_type == "depth_image"

    def forward(
        self,
        scene_image: torch.Tensor,
        pose: torch.Tensor | None = None,
        pose_depth_image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        image_tokens = self.image_encoder(scene_image)
        if self.config.architecture == "vector_mlp":
            if pose is None:
                raise ValueError("PoseImageEncoder architecture 'vector_mlp' requires a pose tensor")
            if self.pose_encoder is None:
                raise RuntimeError("Pose encoder is not initialized")
            pose_tokens = self.pose_encoder(pose)
            return self.fusion(image_tokens, pose_tokens)
        if pose_depth_image is None:
            raise ValueError(
                "PoseImageEncoder depth architectures require pose_depth_image; set data.load_depth=true and pass pose_depth_image"
            )
        if self.pose_depth_encoder is None or self.decoder is None:
            raise RuntimeError("Depth architecture components are not initialized")
        pose_tokens = self.pose_depth_encoder(pose_depth_image)
        fused_tokens = self.fusion(image_tokens, pose_tokens)
        return self.decoder(fused_tokens)
