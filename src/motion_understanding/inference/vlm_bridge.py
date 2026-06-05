from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from types import MethodType
from typing import Any, Iterator, Literal

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling

VisionSourceMode = Literal["native", "teacher_swap", "student_swap"]


@dataclass(frozen=True, slots=True)
class VisionSwapHandle:
    attr_name: str
    original_module: Any


class _RuntimeInputVisionTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._runtime_inputs: dict[str, Any] = {}

    def set_runtime_inputs(self, **kwargs: Any) -> None:
        self._runtime_inputs = dict(kwargs)

    def clear_runtime_inputs(self) -> None:
        self._runtime_inputs = {}

    def _resolve_runtime_input(self, key: str, explicit: Any = None) -> Any:
        runtime_value = self._runtime_inputs.get(key)
        if runtime_value is not None:
            return runtime_value
        return explicit


class TeacherVisionTower(_RuntimeInputVisionTower):
    def __init__(self, teacher: nn.Module) -> None:
        super().__init__()
        self.teacher = teacher

    def forward(self, pixel_values: torch.Tensor | None = None, **_: Any) -> BaseModelOutputWithPooling:
        image = self._resolve_runtime_input("teacher_image", pixel_values)
        if image is None:
            raise ValueError("TeacherVisionTower requires teacher_image or pixel_values")
        with torch.no_grad():
            last_hidden_state = self.teacher.encode_image(image)
        pooler_output = last_hidden_state.mean(dim=1)
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
        )


class StudentVisionTower(_RuntimeInputVisionTower):
    def __init__(self, student: nn.Module) -> None:
        super().__init__()
        self.student = student

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        *,
        scene_image: torch.Tensor | None = None,
        pose: torch.Tensor | None = None,
        pose_depth_image: torch.Tensor | None = None,
        **_: Any,
    ) -> BaseModelOutputWithPooling:
        image = self._resolve_runtime_input("scene_image", scene_image)
        if image is None:
            image = pixel_values
        if image is None:
            raise ValueError("StudentVisionTower requires pixel_values or scene_image")
        if pixel_values is not None and image is not pixel_values:
            _validate_runtime_batch_size(
                tensor_name="scene_image",
                tensor=image,
                expected_batch_size=int(pixel_values.shape[0]),
            )
        image = self._prepare_scene_image(image)
        pose_tensor = self._resolve_runtime_input("pose", pose)
        pose_depth_tensor = self._resolve_runtime_input("pose_depth_image", pose_depth_image)
        if getattr(self.student, "requires_pose_depth", False):
            if pose_depth_tensor is None:
                raise ValueError("StudentVisionTower requires pose_depth_image for the current student model")
        elif pose_tensor is None:
            raise ValueError("StudentVisionTower requires a pose tensor")
        expected_batch_size = int(image.shape[0])
        if pose_tensor is not None:
            _validate_runtime_batch_size(
                tensor_name="pose",
                tensor=pose_tensor,
                expected_batch_size=expected_batch_size,
            )
        if pose_depth_tensor is not None:
            _validate_runtime_batch_size(
                tensor_name="pose_depth_image",
                tensor=pose_depth_tensor,
                expected_batch_size=expected_batch_size,
            )
        last_hidden_state = self.student(image, pose=pose_tensor, pose_depth_image=pose_depth_tensor)
        pooler_output = last_hidden_state.mean(dim=1)
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
        )

    def _prepare_scene_image(self, image: torch.Tensor) -> torch.Tensor:
        target_size = int(getattr(self.student.image_encoder, "input_image_size", image.shape[-1]))
        if image.shape[-2:] == (target_size, target_size):
            return image
        return F.interpolate(image, size=(target_size, target_size), mode="bilinear", align_corners=False)


def _validate_runtime_batch_size(*, tensor_name: str, tensor: torch.Tensor, expected_batch_size: int) -> None:
    if tensor.ndim == 0:
        raise ValueError(f"{tensor_name} must include a batch dimension")
    if int(tensor.shape[0]) != expected_batch_size:
        raise ValueError(
            f"{tensor_name} batch size {int(tensor.shape[0])} must match image batch size {expected_batch_size}"
        )


def _resolve_attr_path(root: Any, attr_path: str) -> tuple[Any, str]:
    current = root
    parts = attr_path.split(".")
    if not parts:
        raise ValueError("Attribute path must not be empty")
    for part in parts[:-1]:
        if not hasattr(current, part):
            raise AttributeError(f"Could not resolve attribute path {attr_path!r} on {type(root).__name__}")
        current = getattr(current, part)
    return current, parts[-1]


def _gemma3_projected_image_features(host_model: nn.Module, vision_outputs: BaseModelOutputWithPooling) -> BaseModelOutputWithPooling:
    projector_weight = host_model.multi_modal_projector.mm_input_projection_weight
    vision_hidden_state = vision_outputs.last_hidden_state.to(device=projector_weight.device, dtype=projector_weight.dtype)
    projected = host_model.multi_modal_projector(vision_hidden_state)
    return BaseModelOutputWithPooling(
        last_hidden_state=vision_hidden_state,
        pooler_output=projected,
        hidden_states=vision_outputs.hidden_states,
        attentions=vision_outputs.attentions,
    )


def _resize_token_grid(last_hidden_state: torch.Tensor, target_tokens: int) -> torch.Tensor:
    batch_size, source_tokens, hidden_size = last_hidden_state.shape
    source_side = int(round(source_tokens**0.5))
    target_side = int(round(target_tokens**0.5))
    if source_side * source_side != source_tokens:
        raise ValueError(f"Source token count must be square, got {source_tokens}")
    if target_side * target_side != target_tokens:
        raise ValueError(f"Target token count must be square, got {target_tokens}")
    if source_tokens == target_tokens:
        return last_hidden_state
    token_grid = last_hidden_state.transpose(1, 2).reshape(batch_size, hidden_size, source_side, source_side)
    resized = F.interpolate(token_grid, size=(target_side, target_side), mode="bilinear", align_corners=False)
    return resized.reshape(batch_size, hidden_size, target_tokens).transpose(1, 2).contiguous()


class Gemma3VisionAdapter(_RuntimeInputVisionTower):
    def __init__(self, *, bridge: _RuntimeInputVisionTower, host_model: nn.Module) -> None:
        super().__init__()
        self.bridge = bridge
        self.host_model = host_model

    def set_runtime_inputs(self, **kwargs: Any) -> None:
        super().set_runtime_inputs(**kwargs)
        self.bridge.set_runtime_inputs(**kwargs)

    def clear_runtime_inputs(self) -> None:
        super().clear_runtime_inputs()
        self.bridge.clear_runtime_inputs()

    def forward(self, pixel_values: torch.Tensor | None = None, **kwargs: Any) -> BaseModelOutputWithPooling:
        bridge_outputs = self.bridge(pixel_values=pixel_values, **kwargs)
        target_tokens = int(self.host_model.config.vision_config.image_size // self.host_model.config.vision_config.patch_size)
        target_tokens = target_tokens * target_tokens
        last_hidden_state = _resize_token_grid(bridge_outputs.last_hidden_state, target_tokens)
        adapted_outputs = BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=bridge_outputs.pooler_output,
            hidden_states=bridge_outputs.hidden_states,
            attentions=bridge_outputs.attentions,
        )
        return _gemma3_projected_image_features(self.host_model, adapted_outputs)


def swap_vlm_vision_tower(model: nn.Module, student: nn.Module, *, attr_name: str | None = None) -> VisionSwapHandle:
    return swap_vlm_vision_module(model, StudentVisionTower(student), attr_name=attr_name)


def swap_vlm_vision_module(model: nn.Module, module: nn.Module, *, attr_name: str | None = None) -> VisionSwapHandle:
    candidate_attrs = [attr_name] if attr_name is not None else [
        "model.vision_tower",
        "vision_model",
        "vision_tower",
        "vision_encoder",
    ]
    for candidate in candidate_attrs:
        if candidate is None:
            continue
        try:
            parent, attr = _resolve_attr_path(model, candidate)
        except AttributeError:
            continue
        if hasattr(parent, attr):
            original = getattr(parent, attr)
            setattr(parent, attr, module)
            return VisionSwapHandle(attr_name=candidate, original_module=original)
    raise AttributeError(f"Could not locate a vision tower on model of type {type(model).__name__}")


def swap_gemma3_image_feature_path(model: nn.Module, module: _RuntimeInputVisionTower) -> VisionSwapHandle:
    if not hasattr(model, "model"):
        raise AttributeError(f"Could not locate nested Gemma3 model on type {type(model).__name__}")
    host_model = model.model
    if not hasattr(host_model, "get_image_features"):
        raise AttributeError(f"Could not locate get_image_features on model of type {type(host_model).__name__}")
    original = host_model.get_image_features
    adapter = Gemma3VisionAdapter(bridge=module, host_model=host_model)

    def patched_get_image_features(self: nn.Module, pixel_values: torch.FloatTensor, **kwargs: Any) -> BaseModelOutputWithPooling:
        return adapter(pixel_values=pixel_values, **kwargs)

    host_model.get_image_features = MethodType(patched_get_image_features, host_model)
    return VisionSwapHandle(attr_name="model.get_image_features", original_module=original)


def restore_vlm_vision_tower(model: nn.Module, handle: VisionSwapHandle) -> None:
    parent, attr = _resolve_attr_path(model, handle.attr_name)
    setattr(parent, attr, handle.original_module)


@contextmanager
def temporary_vlm_vision_swap(model: nn.Module, module: nn.Module, *, attr_name: str | None = None) -> Iterator[VisionSwapHandle]:
    handle = swap_vlm_vision_module(model, module, attr_name=attr_name)
    try:
        yield handle
    finally:
        restore_vlm_vision_tower(model, handle)


@contextmanager
def temporary_gemma3_image_feature_swap(model: nn.Module, module: _RuntimeInputVisionTower) -> Iterator[VisionSwapHandle]:
    handle = swap_gemma3_image_feature_path(model, module)
    try:
        yield handle
    finally:
        restore_vlm_vision_tower(model, handle)
