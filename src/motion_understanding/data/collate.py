from __future__ import annotations

from typing import Any

import torch


def pose_image_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("pose_image_collate received an empty batch")
    return {
        "scene_image": torch.stack([item["scene_image"] for item in batch], dim=0),
        "teacher_image": torch.stack([item["teacher_image"] for item in batch], dim=0),
        "pose": torch.stack([item["pose"] for item in batch], dim=0),
        "meta": [item["meta"] for item in batch],
    }
