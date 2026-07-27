from __future__ import annotations

import json

import pytest
import torch

from motion_understanding.data import PoseImageDataConfig, PoseImageDataModule, pose_image_collate
from motion_understanding.data.datasets import PoseImageDataset
from motion_understanding.data.transforms import build_image_transform
from motion_understanding.utils.io import load_manifest

TEACHER_EMBEDDING_KEY = "google__siglip-so400m-patch14-384"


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
    assert sample["meta"]["background_path"].endswith("background.jpg")


def test_pose_image_dataset_selects_alternate_video_background(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        image_transform=build_image_transform(32),
        teacher_image_transform=build_image_transform(32),
        background_filename="background_omnieraser.jpg",
    )

    sample = dataset[0]

    assert sample["meta"]["background_path"].endswith("background_omnieraser.jpg")
    assert "/frames/" not in sample["meta"]["background_path"]


def test_pose_image_dataset_missing_configured_background_fails(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)

    with pytest.raises(FileNotFoundError, match="missing_background.jpg"):
        PoseImageDataset(
            manifest_path=sample_pose_dataset,
            video_records=manifest["videos"][:1],
            background_filename="missing_background.jpg",
        )


def test_pose_image_dataset_can_skip_missing_configured_background(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    missing_background = sample_pose_dataset.parent / "170915_office1" / "kinect_50_01" / "background_omnieraser.jpg"
    missing_background.unlink()

    with pytest.warns(UserWarning, match="Skipped 2 frame"):
        dataset = PoseImageDataset(
            manifest_path=sample_pose_dataset,
            video_records=manifest["videos"],
            background_filename="background_omnieraser.jpg",
            skip_missing_background=True,
        )

    assert len(dataset) == 4
    assert dataset.skipped_missing_background == 2
    assert all("kinect_50_01" not in sample.video_id for sample in dataset.samples)


def test_pose_image_dataset_rejects_unsafe_background_filename(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)

    with pytest.raises(ValueError, match="background_filename"):
        PoseImageDataset(
            manifest_path=sample_pose_dataset,
            video_records=manifest["videos"][:1],
            background_filename="../background.jpg",
        )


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


def test_pose_image_dataset_loads_teacher_tokens(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        load_teacher_embeddings=True,
        teacher_embedding_key=TEACHER_EMBEDDING_KEY,
        teacher_embedding_num_tokens=4,
        teacher_embedding_token_dim=8,
    )
    sample = dataset[0]
    assert sample["teacher_tokens"].shape == (4, 8)
    assert sample["meta"]["teacher_embedding_path"].endswith(f"{TEACHER_EMBEDDING_KEY}.npz")


def test_pose_image_collate_stacks_teacher_tokens(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        load_teacher_embeddings=True,
        teacher_embedding_key=TEACHER_EMBEDDING_KEY,
    )
    batch = pose_image_collate([dataset[0], dataset[1]])
    assert batch["teacher_tokens"].shape == (2, 4, 8)


def test_pose_image_dataset_missing_teacher_tokens_fails(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    embedding_path = sample_pose_dataset.parent / "170915_office1" / "kinect_50_01" / "frames" / "000001" / "precomputed_teacher_embedding" / f"{TEACHER_EMBEDDING_KEY}.npz"
    embedding_path.unlink()
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        load_teacher_embeddings=True,
        teacher_embedding_key=TEACHER_EMBEDDING_KEY,
    )
    with pytest.raises(FileNotFoundError, match="Teacher embedding not found"):
        _ = dataset[0]


def test_pose_image_dataset_wrong_teacher_token_shape_fails(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        load_teacher_embeddings=True,
        teacher_embedding_key=TEACHER_EMBEDDING_KEY,
        teacher_embedding_num_tokens=5,
        teacher_embedding_token_dim=8,
    )
    with pytest.raises(ValueError, match="num_tokens mismatch"):
        _ = dataset[0]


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


def test_pose_image_dataset_loads_reference_captions(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        load_reference_captions=True,
        reference_caption_model_key="google/gemma-3-4b-it__google/siglip-so400m-patch14-384",
    )
    sample = dataset[0]
    assert sample["reference_captions"]["model_key"] == "google/gemma-3-4b-it__google/siglip-so400m-patch14-384"
    assert len(sample["reference_captions"]["captions"]) == 2
    assert sample["meta"]["reference_captions_path"].endswith("reference_captions.json")


def test_pose_image_dataset_missing_reference_captions_fails(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    reference_path = sample_pose_dataset.parent / "170915_office1" / "kinect_50_01" / "frames" / "000001" / "reference_captions.json"
    reference_path.unlink()
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        load_reference_captions=True,
    )
    with pytest.raises(FileNotFoundError, match="Reference captions file not found"):
        _ = dataset[0]


def test_pose_image_dataset_unknown_reference_model_key_fails(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        load_reference_captions=True,
        reference_caption_model_key="missing/model",
    )
    with pytest.raises(KeyError, match="Reference caption model key"):
        _ = dataset[0]


def test_pose_image_collate_preserves_reference_captions(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    dataset = PoseImageDataset(
        manifest_path=sample_pose_dataset,
        video_records=manifest["videos"][:1],
        load_reference_captions=True,
    )
    batch = pose_image_collate([dataset[0], dataset[1]])
    assert isinstance(batch["reference_captions"], list)
    assert len(batch["reference_captions"]) == 2


def test_pose_image_collate_rejects_mixed_reference_captions() -> None:
    batch = [
        {
            "scene_image": torch.zeros(3, 4, 4),
            "teacher_image": torch.zeros(3, 4, 4),
            "pose": torch.zeros(204),
            "meta": {},
            "reference_captions": {"captions": ["a"]},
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


def test_datamodule_build_dataset_for_split_can_enable_reference_captions(sample_pose_dataset):
    datamodule = PoseImageDataModule(
        PoseImageDataConfig(
            manifest_path=str(sample_pose_dataset),
            image_size=32,
            load_reference_captions=False,
        )
    )
    datamodule.setup("fit")

    dataset = datamodule.build_dataset_for_split(
        "val",
        load_reference_captions=True,
        reference_caption_model_key="google/gemma-3-4b-it__google/siglip-so400m-patch14-384",
        max_samples=1,
    )

    assert len(dataset) == 1
    sample = dataset[0]
    assert dataset.load_reference_captions is True
    assert dataset.reference_caption_model_key == "google/gemma-3-4b-it__google/siglip-so400m-patch14-384"
    assert sample["reference_captions"]["captions"]


def test_datamodule_person_selection_override_is_frame_level_and_non_mutating(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    video_record = manifest["videos"][0]
    video_dir = sample_pose_dataset.parent / video_record["sequence_id"] / video_record["video_id"]
    for detections_path in sorted((video_dir / "frames").glob("*/detections.json")):
        detections = json.loads(detections_path.read_text(encoding="utf-8"))
        detections["num_persons"] = 2
        detections["persons"] = [
            {"person_id": 0, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]},
            {"person_id": 1, "bbox_xyxy": [12.0, 0.0, 22.0, 10.0]},
        ]
        detections_path.write_text(json.dumps(detections), encoding="utf-8")

    datamodule = PoseImageDataModule(
        PoseImageDataConfig(
            manifest_path=str(sample_pose_dataset),
            image_size=32,
            person_selection="all",
        )
    )
    datamodule.split_records = {"train": [video_record]}

    all_people = datamodule.build_dataset_for_split("train")
    primary_only = datamodule.build_dataset_for_split("train", person_selection="primary")

    assert len(all_people) == 4
    assert len(primary_only) == 2
    assert [sample.person_index for sample in primary_only.samples] == [0, 0]
    assert len({sample.frame_index for sample in primary_only.samples}) == 2
    assert datamodule.config.person_selection == "all"


def test_datamodule_passes_background_filename_to_dataset(sample_pose_dataset):
    datamodule = PoseImageDataModule(
        PoseImageDataConfig(
            manifest_path=str(sample_pose_dataset),
            image_size=32,
            background_filename="background_omnieraser.jpg",
        )
    )
    datamodule.setup("fit")

    assert datamodule.val_dataset is not None
    sample = datamodule.val_dataset[0]
    assert sample["meta"]["background_path"].endswith("background_omnieraser.jpg")


def test_datamodule_passes_skip_missing_background_to_dataset(sample_pose_dataset):
    manifest = load_manifest(sample_pose_dataset)
    missing_background = sample_pose_dataset.parent / "170915_office1" / "kinect_50_01" / "background_omnieraser.jpg"
    missing_background.unlink()

    datamodule = PoseImageDataModule(
        PoseImageDataConfig(
            manifest_path=str(sample_pose_dataset),
            image_size=32,
            split_strategy="manifest",
            background_filename="background_omnieraser.jpg",
            skip_missing_background=True,
        )
    )
    datamodule.split_records = {"train": manifest["videos"]}

    with pytest.warns(UserWarning, match="Skipped 2 frame"):
        dataset = datamodule.build_dataset_for_split("train")

    assert dataset.skipped_missing_background == 2
