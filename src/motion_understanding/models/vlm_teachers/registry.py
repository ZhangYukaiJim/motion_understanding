from __future__ import annotations

from typing import Any, Mapping

from .base import FrozenRandomVisionTeacher, VisionTeacherConfig
from .clip import ClipVisionTeacher
from .siglip import SiglipVisionTeacher


def build_teacher(config: Mapping[str, Any] | None):
    if config is None:
        return FrozenRandomVisionTeacher()
    teacher_name = str(config.get("name", "random")).lower()
    teacher_config = VisionTeacherConfig(
        name=teacher_name,
        image_size=int(config.get("image_size", 224)),
        token_dim=int(config.get("token_dim", 768)),
        num_tokens=int(config.get("num_tokens", 196)),
        allow_random_fallback=bool(config.get("allow_random_fallback", False)),
    )
    if teacher_name in {"random", "none"}:
        return FrozenRandomVisionTeacher(teacher_config)
    if teacher_name == "siglip":
        return SiglipVisionTeacher(
            teacher_config,
            pretrained_model_name=str(config.get("pretrained_model_name", "google/siglip-base-patch16-224")),
        )
    if teacher_name == "clip":
        return ClipVisionTeacher(
            teacher_config,
            pretrained_model_name=str(config.get("pretrained_model_name", "openai/clip-vit-base-patch32")),
        )
    raise KeyError(f"Unsupported teacher name: {teacher_name}")
