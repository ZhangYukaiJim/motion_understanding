from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling


@dataclass(frozen=True, slots=True)
class VisionSwapHandle:
    attr_name: str
    original_module: nn.Module


class StudentVisionTower(nn.Module):
    def __init__(self, student: nn.Module) -> None:
        super().__init__()
        self.student = student

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        *,
        scene_image: torch.Tensor | None = None,
        pose: torch.Tensor | None = None,
        **_: Any,
    ) -> BaseModelOutputWithPooling:
        image = scene_image if scene_image is not None else pixel_values
        if image is None:
            raise ValueError("StudentVisionTower requires pixel_values or scene_image")
        if pose is None:
            raise ValueError("StudentVisionTower requires a pose tensor")
        last_hidden_state = self.student(image, pose)
        pooler_output = last_hidden_state.mean(dim=1)
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
        )


def swap_vlm_vision_tower(model: nn.Module, student: nn.Module, *, attr_name: str | None = None) -> VisionSwapHandle:
    candidate_attrs = [attr_name] if attr_name is not None else ["vision_model", "vision_tower", "vision_encoder"]
    for candidate in candidate_attrs:
        if candidate is not None and hasattr(model, candidate):
            original = getattr(model, candidate)
            setattr(model, candidate, StudentVisionTower(student))
            return VisionSwapHandle(attr_name=candidate, original_module=original)
    raise AttributeError(f"Could not locate a vision tower on model of type {type(model).__name__}")
