from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_POSE_DEPTH_CHANNELS = ("depth", "mask")


def load_pose_depth_tensors(
    depth_npz_path: str | Path,
    *,
    image_size: int | tuple[int, int] | None = None,
    depth_max_meters: float = 10.0,
    pose_depth_channels: Sequence[str] = DEFAULT_POSE_DEPTH_CHANNELS,
) -> dict[str, torch.Tensor]:
    depth_path = Path(depth_npz_path).expanduser().resolve()
    if not depth_path.exists():
        raise FileNotFoundError(f"Depth artifact not found: {depth_path}")
    with np.load(depth_path, allow_pickle=False) as depth_npz:
        required_keys = {"depth", "mask"}
        missing_keys = sorted(required_keys.difference(depth_npz.files))
        if missing_keys:
            raise KeyError(f"Depth artifact {depth_path} is missing keys: {missing_keys}")
        depth_image = torch.from_numpy(np.asarray(depth_npz["depth"], dtype=np.float32)).unsqueeze(0)
        depth_mask = torch.from_numpy(np.asarray(depth_npz["mask"], dtype=np.float32)).unsqueeze(0)
    depth_image, depth_mask = resize_depth_tensors(depth_image, depth_mask, image_size=image_size)
    pose_depth_image = build_pose_depth_image(
        depth_image,
        depth_mask,
        depth_max_meters=depth_max_meters,
        pose_depth_channels=pose_depth_channels,
    )
    return {
        "depth_image": depth_image,
        "depth_mask": depth_mask,
        "pose_depth_image": pose_depth_image,
    }


def resize_depth_tensors(
    depth_image: torch.Tensor,
    depth_mask: torch.Tensor,
    *,
    image_size: int | tuple[int, int] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if depth_image.ndim != 3 or depth_mask.ndim != 3:
        raise ValueError(
            f"Depth tensors must have shape [C, H, W], got {tuple(depth_image.shape)} and {tuple(depth_mask.shape)}"
        )
    target_size = _normalize_image_size(image_size)
    if target_size is None or depth_image.shape[-2:] == target_size:
        return depth_image.float(), depth_mask.float().clamp_(0.0, 1.0)
    resized_depth = F.interpolate(
        depth_image.unsqueeze(0).float(),
        size=target_size,
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    resized_mask = F.interpolate(
        depth_mask.unsqueeze(0).float(),
        size=target_size,
        mode="nearest",
    ).squeeze(0)
    return resized_depth, resized_mask.clamp_(0.0, 1.0)


def build_pose_depth_image(
    depth_image: torch.Tensor,
    depth_mask: torch.Tensor,
    *,
    depth_max_meters: float = 10.0,
    pose_depth_channels: Sequence[str] = DEFAULT_POSE_DEPTH_CHANNELS,
) -> torch.Tensor:
    if depth_image.shape != depth_mask.shape:
        raise ValueError(f"depth_image and depth_mask must match, got {depth_image.shape} vs {depth_mask.shape}")
    if depth_max_meters <= 0.0:
        raise ValueError(f"depth_max_meters must be positive, got {depth_max_meters}")
    if not pose_depth_channels:
        raise ValueError("pose_depth_channels must not be empty")
    mask = depth_mask.float().clamp(0.0, 1.0)
    normalized_depth = depth_image.float().clamp(min=0.0, max=depth_max_meters) / depth_max_meters
    normalized_depth = normalized_depth * mask
    channels: list[torch.Tensor] = []
    for channel_name in pose_depth_channels:
        if channel_name == "depth":
            channels.append(normalized_depth)
            continue
        if channel_name == "mask":
            channels.append(mask)
            continue
        raise KeyError(f"Unsupported pose depth channel: {channel_name!r}")
    return torch.cat(channels, dim=0)


def _normalize_image_size(image_size: int | tuple[int, int] | None) -> tuple[int, int] | None:
    if image_size is None:
        return None
    if isinstance(image_size, int):
        return (image_size, image_size)
    if len(image_size) != 2:
        raise ValueError(f"image_size must be an int or length-2 tuple, got {image_size}")
    return (int(image_size[0]), int(image_size[1]))
