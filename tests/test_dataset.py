from __future__ import annotations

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
    )
    sample = dataset[0]
    assert sample["depth_image"].shape == (1, 32, 32)
    assert sample["depth_mask"].shape == (1, 32, 32)
    assert float(sample["depth_image"].mean()) == 2.0
