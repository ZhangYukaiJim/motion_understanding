from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from motion_understanding.models.components.image_encoder import SceneImageEncoder, SceneImageEncoderConfig
from motion_understanding.models.vlm_teachers.base import FrozenRandomVisionTeacher, VisionTeacherConfig
from motion_understanding.models.vlm_teachers.registry import build_teacher
from motion_understanding.utils.logging import build_optional_wandb_logger


def test_scene_image_encoder_surfaces_timm_create_model_errors(monkeypatch: pytest.MonkeyPatch):
    def raise_create_model(*_args, **_kwargs):
        raise RuntimeError("pretrained weights unavailable")

    monkeypatch.setattr(
        "motion_understanding.models.components.image_encoder.timm.create_model",
        raise_create_model,
    )

    with pytest.raises(RuntimeError, match="pretrained weights unavailable"):
        SceneImageEncoder(SceneImageEncoderConfig(pretrained=True))


def test_teacher_config_defaults_to_strict_random_fallback_false():
    assert VisionTeacherConfig().allow_random_fallback is False


def test_build_teacher_defaults_to_no_random_fallback(monkeypatch: pytest.MonkeyPatch):
    class BrokenSiglipVisionModel:
        @staticmethod
        def from_pretrained(_name: str):
            raise RuntimeError("siglip unavailable")

    transformers_module = ModuleType("transformers")
    transformers_module.SiglipVisionModel = BrokenSiglipVisionModel
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)

    with pytest.raises(RuntimeError, match="siglip unavailable"):
        build_teacher(
            {
                "name": "siglip",
                "pretrained_model_name": "missing-local-model",
                "image_size": 32,
                "token_dim": 24,
                "num_tokens": 16,
            }
        )


def test_siglip_teacher_config_is_strict_by_default():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "model" / "vlm_teacher_siglip.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["allow_random_fallback"] is False


def test_build_teacher_still_supports_explicit_random_fallback(monkeypatch: pytest.MonkeyPatch):
    class BrokenSiglipVisionModel:
        @staticmethod
        def from_pretrained(_name: str):
            raise RuntimeError("siglip unavailable")

    transformers_module = ModuleType("transformers")
    transformers_module.SiglipVisionModel = BrokenSiglipVisionModel
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)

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

    assert isinstance(teacher.fallback, FrozenRandomVisionTeacher)


def test_build_optional_wandb_logger_returns_none_when_not_requested_and_wandb_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    for name in ("WANDB_MODE", "WANDB_API_KEY", "WANDB_PROJECT"):
        monkeypatch.delenv(name, raising=False)

    original_import = __import__

    def missing_wandb(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "wandb":
            raise ImportError("wandb missing")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", missing_wandb)

    assert build_optional_wandb_logger(tmp_path, "exp") is None


def test_build_optional_wandb_logger_raises_when_requested_and_wandb_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("WANDB_MODE", "offline")

    original_import = __import__

    def missing_wandb(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "wandb":
            raise ImportError("wandb missing")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", missing_wandb)

    with pytest.raises(RuntimeError, match="explicitly requested"):
        build_optional_wandb_logger(tmp_path, "exp")


def test_build_optional_wandb_logger_raises_when_requested_and_logger_init_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("WANDB_PROJECT", "motion-understanding-tests")
    fake_wandb = SimpleNamespace(Settings=lambda **_kwargs: object())
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    def raise_wandb_logger(**_kwargs):
        raise RuntimeError("logger init failed")

    monkeypatch.setattr("motion_understanding.utils.logging.WandbLogger", raise_wandb_logger)

    with pytest.raises(RuntimeError, match="WandbLogger initialization failed"):
        build_optional_wandb_logger(tmp_path, "exp")
