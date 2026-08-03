from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from motion_understanding.models import PoseImageEncoder, PoseImageEncoderConfig
from motion_understanding.lightning import PoseImageDistillLightningModule, PoseImageOptimizationConfig
from motion_understanding.losses import EmbeddingMatchLossConfig


class FakeSiglipEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(32, 32) for _ in range(4))


class FakeSiglipVisionModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            image_size=28,
            patch_size=7,
            hidden_size=32,
            num_hidden_layers=4,
        )
        self.patch_projection = torch.nn.Conv2d(3, 32, kernel_size=7, stride=7)
        self.encoder = FakeSiglipEncoder()
        self.post_layernorm = torch.nn.LayerNorm(32)

    def forward(
        self,
        *,
        pixel_values: torch.Tensor,
        output_hidden_states: bool,
        return_dict: bool,
    ):
        assert output_hidden_states is True
        assert return_dict is True
        tokens = self.patch_projection(pixel_values).flatten(2).transpose(1, 2)
        hidden_states = [tokens]
        for layer in self.encoder.layers:
            tokens = tokens + torch.tanh(layer(tokens))
            hidden_states.append(tokens)
        return SimpleNamespace(last_hidden_state=self.post_layernorm(tokens), hidden_states=tuple(hidden_states))


def _patch_siglip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "transformers.SiglipVisionModel.from_pretrained",
        lambda *_args, **_kwargs: FakeSiglipVisionModel(),
    )


def _config(**overrides) -> PoseImageEncoderConfig:
    kwargs = {
        "architecture": "siglip_pose_residual_adapter",
        "pose_input_type": "depth_image",
        "siglip_pretrained_model_name": "fake/siglip",
        "siglip_patch_size": 7,
        "adapter_source_layers": (1, 2, 3),
        "adapter_hidden_dim": 16,
        "pose_depth_in_chans": 2,
        "pose_patch_bottleneck_dim": 16,
        "pose_patch_layers": 2,
        "pose_dropout": 0.0,
        "token_dim": 32,
        "num_tokens": 16,
        "residual_gate_dilation_tokens": 1,
        "teacher": {
            "name": "siglip",
            "pretrained_model_name": "fake/siglip",
            "image_size": 28,
            "token_dim": 32,
            "num_tokens": 16,
        },
    }
    kwargs.update(overrides)
    return PoseImageEncoderConfig(**kwargs)


def test_siglip_pose_residual_adapter_shape_and_exact_identity(monkeypatch: pytest.MonkeyPatch):
    _patch_siglip(monkeypatch)
    model = PoseImageEncoder(_config())
    scene = torch.randn(2, 3, 28, 28)
    pose_depth = torch.randn(2, 2, 28, 28)

    expected = model.image_encoder(scene)
    actual = model(scene, pose_depth_image=pose_depth)

    assert tuple(actual.shape) == (2, 16, 32)
    assert model.decoder is None
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_siglip_tower_stays_frozen_and_adapter_receives_gradient(monkeypatch: pytest.MonkeyPatch):
    _patch_siglip(monkeypatch)
    model = PoseImageEncoder(_config())
    model.train()

    assert model.image_encoder.training is False
    assert model.image_encoder.model.training is False
    assert all(not parameter.requires_grad for parameter in model.image_encoder.parameters())

    output = model(
        torch.randn(2, 3, 28, 28),
        pose_depth_image=torch.randn(2, 2, 28, 28),
    )
    output.square().mean().backward()

    assert all(parameter.grad is None for parameter in model.image_encoder.parameters())
    assert model.fusion.adapters[0].residual_output.weight.grad is not None
    assert torch.count_nonzero(model.fusion.adapters[0].residual_output.weight.grad) > 0


def test_siglip_pose_residual_adapter_changes_after_update(monkeypatch: pytest.MonkeyPatch):
    _patch_siglip(monkeypatch)
    model = PoseImageEncoder(_config())
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-2)
    scene = torch.randn(2, 3, 28, 28)
    pose_depth = torch.randn(2, 2, 28, 28)
    target = torch.randn(2, 16, 32)

    for _ in range(2):
        optimizer.zero_grad()
        loss = (model(scene, pose_depth_image=pose_depth) - target).square().mean()
        loss.backward()
        optimizer.step()

    assert model.pose_depth_encoder.patch_stem.weight.grad is not None
    assert torch.count_nonzero(model.pose_depth_encoder.patch_stem.weight.grad) > 0
    assert not torch.equal(model(scene, pose_depth_image=pose_depth), model.image_encoder(scene))


def test_siglip_pose_residual_adapter_requires_matching_depth_input(monkeypatch: pytest.MonkeyPatch):
    _patch_siglip(monkeypatch)
    model = PoseImageEncoder(_config())

    with pytest.raises(ValueError, match="requires pose_depth_image"):
        model(torch.randn(1, 3, 28, 28))
    with pytest.raises(ValueError, match="Pose-depth input"):
        model(torch.randn(1, 3, 28, 28), pose_depth_image=torch.randn(1, 1, 28, 28))


def test_siglip_pose_residual_adapter_rejects_teacher_mismatch(monkeypatch: pytest.MonkeyPatch):
    _patch_siglip(monkeypatch)
    with pytest.raises(ValueError, match="same pretrained model"):
        PoseImageEncoder(
            _config(
                teacher={
                    "name": "siglip",
                    "pretrained_model_name": "different/siglip",
                    "image_size": 28,
                    "token_dim": 32,
                    "num_tokens": 16,
                }
            )
        )


def test_siglip_selective_unfreeze_and_optimizer_learning_rates(monkeypatch: pytest.MonkeyPatch):
    _patch_siglip(monkeypatch)
    model_config = _config(siglip_trainable_top_layers=1)
    module = PoseImageDistillLightningModule(
        model_config=model_config,
        loss_config=EmbeddingMatchLossConfig(),
        optimization_config=PoseImageOptimizationConfig(
            learning_rate=1e-4,
            pretrained_learning_rate=1e-5,
        ),
        use_precomputed_teacher_embeddings=True,
    )
    module._trainer = SimpleNamespace(max_epochs=2)

    image_parameters = dict(module.student.image_encoder.model.named_parameters())
    assert all(not parameter.requires_grad for name, parameter in image_parameters.items() if "encoder.layers.3" not in name and "post_layernorm" not in name)
    assert all(parameter.requires_grad for name, parameter in image_parameters.items() if "encoder.layers.3" in name or "post_layernorm" in name)
    module.train()
    assert module.student.image_encoder.model.encoder.layers[2].training is False
    assert module.student.image_encoder.model.encoder.layers[3].training is True
    assert module.student.image_encoder.model.post_layernorm.training is True

    optimizer = module.configure_optimizers()["optimizer"]
    learning_rates = {group["group_name"]: group["lr"] for group in optimizer.param_groups}
    assert learning_rates == {"task": 1e-4, "pretrained": 1e-5}
