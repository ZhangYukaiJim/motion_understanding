from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from motion_understanding.utils.config import _load_yaml

from .pose_image_encoder import PoseImageEncoderConfig


def build_pose_image_encoder_config(config: Mapping[str, Any]) -> PoseImageEncoderConfig:
    kwargs = dict(config)
    config_path = kwargs.pop("_config_path", None)
    kwargs.pop("checkpoint_path", None)
    teacher_config_ref = kwargs.pop("teacher_config", None)
    teacher = {}
    if teacher_config_ref is not None:
        teacher_path = Path(teacher_config_ref)
        if config_path is not None and not teacher_path.is_absolute():
            config_dir = Path(config_path).resolve().parent
            base_candidate = (config_dir / teacher_path).resolve()
            repo_candidate = (Path(__file__).resolve().parents[3] / teacher_path).resolve()
            teacher_path = base_candidate if base_candidate.exists() else repo_candidate
        teacher = _load_yaml(teacher_path)
    kwargs["teacher"] = teacher
    return PoseImageEncoderConfig(**kwargs)
