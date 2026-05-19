from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from motion_understanding.models import PoseImageEncoder, PoseImageEncoderConfig


def test_pose_image_encoder_shape(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    model = PoseImageEncoder(PoseImageEncoderConfig(num_tokens=16, token_dim=32, pose_input_dim=204))
    scene = torch.randn(2, 3, 32, 32)
    pose = torch.randn(2, 204)
    output = model(scene, pose)
    assert output.shape == (2, 16, 32)


class TinyTokenBackbone(torch.nn.Module):
    def __init__(self, *, in_chans: int, num_features: int = 24, spatial_size: int = 4) -> None:
        super().__init__()
        self.in_chans = in_chans
        self.num_features = num_features
        self.spatial_size = spatial_size
        self.patch_embed = SimpleNamespace(img_size=(32, 32))
        self.proj = torch.nn.Conv2d(in_chans, num_features, kernel_size=1)

    def forward_features(self, image: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.adaptive_avg_pool2d(image, (self.spatial_size, self.spatial_size))
        return self.proj(pooled)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.forward_features(image)


def _patch_timm_create_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def create_model(_name: str, *, in_chans: int = 3, **_kwargs):
        return TinyTokenBackbone(in_chans=in_chans)

    monkeypatch.setattr("motion_understanding.models.components.image_encoder.timm.create_model", create_model)


@pytest.mark.parametrize(
    ("architecture", "fusion_type"),
    [
        ("pose_depth_gated_query_decoder", "aligned_gated"),
        ("pose_depth_cross_attention_query_decoder", "cross_attention"),
    ],
)
def test_pose_depth_query_decoder_shapes(monkeypatch: pytest.MonkeyPatch, architecture: str, fusion_type: str):
    _patch_timm_create_model(monkeypatch)
    model = PoseImageEncoder(
        PoseImageEncoderConfig(
            architecture=architecture,
            pose_input_type="depth_image",
            image_backbone_name="fake_backbone",
            pose_depth_backbone_name="fake_backbone",
            pose_depth_in_chans=2,
            token_dim=32,
            num_tokens=16,
            fusion_type=fusion_type,
            fusion_hidden_dim=48,
            fusion_layers=2,
            fusion_num_heads=4,
            decoder_layers=2,
            query_num_heads=4,
        )
    )
    output = model(torch.randn(2, 3, 32, 32), pose_depth_image=torch.randn(2, 2, 32, 32))
    assert output.shape == (2, 16, 32)


def test_pose_depth_query_decoder_requires_pose_depth_image(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    model = PoseImageEncoder(
        PoseImageEncoderConfig(
            architecture="pose_depth_gated_query_decoder",
            pose_input_type="depth_image",
            image_backbone_name="fake_backbone",
            pose_depth_backbone_name="fake_backbone",
            pose_depth_in_chans=2,
            token_dim=32,
            num_tokens=16,
            fusion_type="aligned_gated",
            query_num_heads=4,
        )
    )
    with pytest.raises(ValueError, match="pose_depth_image"):
        model(torch.randn(2, 3, 32, 32))


def test_cross_attention_fusion_validates_head_divisibility(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    with pytest.raises(ValueError, match="fusion_num_heads"):
        PoseImageEncoder(
            PoseImageEncoderConfig(
                architecture="pose_depth_cross_attention_query_decoder",
                pose_input_type="depth_image",
                image_backbone_name="fake_backbone",
                pose_depth_backbone_name="fake_backbone",
                pose_depth_in_chans=2,
                token_dim=30,
                num_tokens=16,
                fusion_type="cross_attention",
                fusion_num_heads=8,
                query_num_heads=5,
            )
        )


def test_query_decoder_validates_head_divisibility(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    with pytest.raises(ValueError, match="query_num_heads"):
        PoseImageEncoder(
            PoseImageEncoderConfig(
                architecture="pose_depth_gated_query_decoder",
                pose_input_type="depth_image",
                image_backbone_name="fake_backbone",
                pose_depth_backbone_name="fake_backbone",
                pose_depth_in_chans=2,
                token_dim=32,
                num_tokens=16,
                fusion_type="aligned_gated",
                query_num_heads=6,
            )
        )


def test_query_decoder_validates_square_queries(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    with pytest.raises(ValueError, match="square"):
        PoseImageEncoder(
            PoseImageEncoderConfig(
                architecture="pose_depth_gated_query_decoder",
                pose_input_type="depth_image",
                image_backbone_name="fake_backbone",
                pose_depth_backbone_name="fake_backbone",
                pose_depth_in_chans=2,
                token_dim=32,
                num_tokens=18,
                fusion_type="aligned_gated",
                query_num_heads=4,
                use_2d_query_pos=True,
            )
        )
