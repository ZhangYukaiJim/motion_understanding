from __future__ import annotations

from typing import Any

import torch


def pose_image_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("pose_image_collate received an empty batch")
    payload = {
        "scene_image": torch.stack([item["scene_image"] for item in batch], dim=0),
        "teacher_image": torch.stack([item["teacher_image"] for item in batch], dim=0),
        "pose": torch.stack([item["pose"] for item in batch], dim=0),
        "meta": [item["meta"] for item in batch],
    }
    for optional_key in ("pose_depth_image", "depth_image", "depth_mask", "teacher_tokens"):
        key_count = sum(1 for item in batch if optional_key in item)
        if key_count == 0:
            continue
        if key_count != len(batch):
            raise ValueError(f"Mixed presence for batch key {optional_key!r} is not supported")
        payload[optional_key] = torch.stack([item[optional_key] for item in batch], dim=0)
    reference_count = sum(1 for item in batch if "reference_captions" in item)
    if reference_count:
        if reference_count != len(batch):
            raise ValueError("Mixed presence for batch key 'reference_captions' is not supported")
        payload["reference_captions"] = [item["reference_captions"] for item in batch]
    return payload
