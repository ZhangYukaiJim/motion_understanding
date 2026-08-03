from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from motion_understanding.lightning import PoseImageDistillLightningModule, PoseImageOptimizationConfig
from motion_understanding.losses import EmbeddingMatchLossConfig
from motion_understanding.models import PoseImageEncoderConfig
from motion_understanding.models.vlm_teachers.base import FrozenRandomVisionTeacher, VisionTeacherConfig


class TinyTokenBackbone(torch.nn.Module):
    def __init__(self, *, in_chans: int, num_features: int = 24, spatial_size: int = 4) -> None:
        super().__init__()
        self.num_features = num_features
        self.patch_embed = SimpleNamespace(img_size=(32, 32))
        self.proj = torch.nn.Conv2d(in_chans, num_features, kernel_size=1)
        self.spatial_size = spatial_size

    def forward_features(self, image: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.adaptive_avg_pool2d(image, (self.spatial_size, self.spatial_size))
        return self.proj(pooled)


def _patch_timm_create_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def create_model(_name: str, *, in_chans: int = 3, **_kwargs):
        return TinyTokenBackbone(in_chans=in_chans)

    monkeypatch.setattr("motion_understanding.models.components.image_encoder.timm.create_model", create_model)


def _patch_random_teacher(monkeypatch: pytest.MonkeyPatch, *, token_dim: int, num_tokens: int) -> None:
    def build_teacher(_config):
        return FrozenRandomVisionTeacher(
            VisionTeacherConfig(name="random", image_size=32, token_dim=token_dim, num_tokens=num_tokens)
        )

    monkeypatch.setattr("motion_understanding.lightning.pose_image_distill_module.build_teacher", build_teacher)


def _model_config() -> PoseImageEncoderConfig:
    return PoseImageEncoderConfig(
        architecture="pose_depth_gated_query_decoder",
        pose_input_type="depth_image",
        image_backbone_name="fake_backbone",
        pose_depth_backbone_name="fake_backbone",
        pose_depth_in_chans=2,
        token_dim=32,
        num_tokens=16,
        fusion_type="aligned_gated",
        query_num_heads=4,
        teacher={"name": "random", "image_size": 32, "token_dim": 32, "num_tokens": 16},
    )


def test_shared_step_consumes_pose_depth_image(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    _patch_random_teacher(monkeypatch, token_dim=32, num_tokens=16)
    module = PoseImageDistillLightningModule(
        model_config=_model_config(),
        loss_config=EmbeddingMatchLossConfig(),
        optimization_config=PoseImageOptimizationConfig(),
    )
    module.log = lambda *args, **kwargs: None
    batch = {
        "scene_image": torch.randn(2, 3, 32, 32),
        "teacher_image": torch.randn(2, 3, 32, 32),
        "pose": torch.randn(2, 204),
        "pose_depth_image": torch.randn(2, 2, 32, 32),
        "meta": [{}, {}],
    }
    loss = module._shared_step(batch, stage="train")
    assert loss.ndim == 0


def test_shared_step_raises_when_pose_depth_missing(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    _patch_random_teacher(monkeypatch, token_dim=32, num_tokens=16)
    module = PoseImageDistillLightningModule(
        model_config=_model_config(),
        loss_config=EmbeddingMatchLossConfig(),
        optimization_config=PoseImageOptimizationConfig(),
    )
    module.log = lambda *args, **kwargs: None
    batch = {
        "scene_image": torch.randn(2, 3, 32, 32),
        "teacher_image": torch.randn(2, 3, 32, 32),
        "pose": torch.randn(2, 204),
        "meta": [{}, {}],
    }
    with pytest.raises(ValueError, match="load_depth=true"):
        module._shared_step(batch, stage="train")


def test_cached_mode_uses_teacher_tokens_without_building_teacher(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)

    def fail_build_teacher(_config):
        raise AssertionError("teacher should not be built")

    monkeypatch.setattr("motion_understanding.lightning.pose_image_distill_module.build_teacher", fail_build_teacher)
    module = PoseImageDistillLightningModule(
        model_config=_model_config(),
        loss_config=EmbeddingMatchLossConfig(),
        optimization_config=PoseImageOptimizationConfig(),
        use_precomputed_teacher_embeddings=True,
    )
    module.log = lambda *args, **kwargs: None
    batch = {
        "scene_image": torch.randn(2, 3, 32, 32),
        "teacher_image": torch.randn(2, 3, 32, 32),
        "pose": torch.randn(2, 204),
        "pose_depth_image": torch.randn(2, 2, 32, 32),
        "teacher_tokens": torch.randn(2, 16, 32),
        "meta": [{}, {}],
    }
    loss = module._shared_step(batch, stage="train")
    assert loss.ndim == 0
    assert module.teacher is None


def test_cached_mode_requires_teacher_tokens(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    module = PoseImageDistillLightningModule(
        model_config=_model_config(),
        loss_config=EmbeddingMatchLossConfig(),
        optimization_config=PoseImageOptimizationConfig(),
        use_precomputed_teacher_embeddings=True,
    )
    module.log = lambda *args, **kwargs: None
    batch = {
        "scene_image": torch.randn(2, 3, 32, 32),
        "teacher_image": torch.randn(2, 3, 32, 32),
        "pose": torch.randn(2, 204),
        "pose_depth_image": torch.randn(2, 2, 32, 32),
        "meta": [{}, {}],
    }
    with pytest.raises(ValueError, match="Cached-token mode requires"):
        module._shared_step(batch, stage="train")


def test_cached_mode_rejects_teacher_token_shape_mismatch(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    module = PoseImageDistillLightningModule(
        model_config=_model_config(),
        loss_config=EmbeddingMatchLossConfig(),
        optimization_config=PoseImageOptimizationConfig(),
        use_precomputed_teacher_embeddings=True,
    )
    module.log = lambda *args, **kwargs: None
    batch = {
        "scene_image": torch.randn(2, 3, 32, 32),
        "teacher_image": torch.randn(2, 3, 32, 32),
        "pose": torch.randn(2, 204),
        "pose_depth_image": torch.randn(2, 2, 32, 32),
        "teacher_tokens": torch.randn(2, 15, 32),
        "meta": [{}, {}],
    }
    with pytest.raises(ValueError, match="shape mismatch"):
        module._shared_step(batch, stage="train")


def test_foreground_weighting_maps_mask_to_token_grid(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    module = PoseImageDistillLightningModule(
        model_config=_model_config(),
        loss_config=EmbeddingMatchLossConfig(
            foreground_boost=2.0,
            foreground_patch_size=8,
        ),
        optimization_config=PoseImageOptimizationConfig(),
        use_precomputed_teacher_embeddings=True,
    )
    mask = torch.zeros(1, 1, 32, 32)
    mask[:, :, :8, :8] = 1.0
    weights, occupancy = module._build_token_weights(
        {"depth_mask": mask},
        torch.zeros(1, 16, 32),
    )

    assert weights is not None
    assert occupancy is not None
    assert tuple(weights.shape) == (1, 16)
    assert occupancy[0, 0] == 1.0
    assert torch.count_nonzero(occupancy) == 1
    assert torch.isclose(weights.mean(), torch.tensor(1.0))
    assert weights[0, 0] > weights[0, 1]


def test_foreground_weighting_requires_mask(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    module = PoseImageDistillLightningModule(
        model_config=_model_config(),
        loss_config=EmbeddingMatchLossConfig(foreground_boost=2.0),
        optimization_config=PoseImageOptimizationConfig(),
        use_precomputed_teacher_embeddings=True,
    )

    with pytest.raises(ValueError, match="depth_mask"):
        module._build_token_weights({}, torch.zeros(1, 16, 32))


def test_foreground_weighting_requires_patch_size_for_non_divisible_grid(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    module = PoseImageDistillLightningModule(
        model_config=_model_config(),
        loss_config=EmbeddingMatchLossConfig(foreground_boost=2.0),
        optimization_config=PoseImageOptimizationConfig(),
        use_precomputed_teacher_embeddings=True,
    )

    with pytest.raises(ValueError, match="foreground_patch_size"):
        module._build_token_weights(
            {"depth_mask": torch.ones(1, 1, 30, 30)},
            torch.zeros(1, 16, 32),
        )


def test_optimizer_excludes_frozen_parameters(monkeypatch: pytest.MonkeyPatch):
    _patch_timm_create_model(monkeypatch)
    module = PoseImageDistillLightningModule(
        model_config=_model_config(),
        loss_config=EmbeddingMatchLossConfig(),
        optimization_config=PoseImageOptimizationConfig(),
        use_precomputed_teacher_embeddings=True,
    )
    frozen_parameter = next(module.student.image_encoder.parameters())
    frozen_parameter.requires_grad = False
    module._trainer = SimpleNamespace(max_epochs=1)
    optimizer = module.configure_optimizers()["optimizer"]
    optimized_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}

    assert id(frozen_parameter) not in optimized_ids
    assert optimized_ids == {id(parameter) for parameter in module.student.parameters() if parameter.requires_grad}
