from __future__ import annotations

import pytest
import torch

from motion_understanding.data import pose_image_collate
from motion_understanding.data.datasets import PoseImageDataset
from motion_understanding.data.transforms import build_image_transform
from motion_understanding.utils.io import load_manifest


def test_pose_image_dataset_loads_fixture(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        image_transform=build_image_transform(32),
        teacher_image_transform=build_image_transform(32),
    )
    sample = dataset[0]
    assert sample["scene_image"].shape == (3, 32, 32)
    assert sample["teacher_image"].shape == (3, 32, 32)
    assert sample["pose"].shape == (204,)
    assert sample["meta"]["sequence_id"] == "170915_office1"


def test_pose_image_dataset_loads_depth_fixture(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        load_depth=True,
        depth_image_size=16,
    )
    sample = dataset[0]
    assert sample["depth_image"].shape == (1, 16, 16)
    assert sample["depth_mask"].shape == (1, 16, 16)
    assert sample["pose_depth_image"].shape == (2, 16, 16)
    assert float(sample["depth_image"].mean()) == 2.0


def test_pose_image_collate_stacks_depth_keys(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        image_transform=build_image_transform(16),
        teacher_image_transform=build_image_transform(16),
        load_depth=True,
        depth_image_size=16,
    )
    batch = pose_image_collate([dataset[0], dataset[1]])
    assert batch["scene_image"].shape == (2, 3, 16, 16)
    assert batch["pose_depth_image"].shape == (2, 2, 16, 16)
    assert batch["depth_image"].shape == (2, 1, 16, 16)
    assert batch["depth_mask"].shape == (2, 1, 16, 16)


def test_pose_image_collate_rejects_mixed_depth_keys() -> None:
    batch = [
        {
            "scene_image": torch.zeros(3, 4, 4),
            "teacher_image": torch.zeros(3, 4, 4),
            "pose": torch.zeros(204),
            "meta": {},
            "pose_depth_image": torch.zeros(2, 4, 4),
        },
        {
            "scene_image": torch.zeros(3, 4, 4),
            "teacher_image": torch.zeros(3, 4, 4),
            "pose": torch.zeros(204),
            "meta": {},
        },
    ]
    with pytest.raises(ValueError, match="Mixed presence"):
        pose_image_collate(batch)
