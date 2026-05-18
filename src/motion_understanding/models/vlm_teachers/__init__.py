"""Teacher model registry."""

from .base import BaseVisionTeacher, FrozenRandomVisionTeacher
from .registry import build_teacher

__all__ = ["BaseVisionTeacher", "FrozenRandomVisionTeacher", "build_teacher"]
