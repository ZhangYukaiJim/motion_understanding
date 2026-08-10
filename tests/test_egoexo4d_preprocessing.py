from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "data_preprocessing" / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from preprocessing.datasets.egoexo4d_local import (
    EgoExo4DLocalDataset,
    evenly_spaced_frame_indices,
    stable_take_shard,
    stable_take_split,
)
from preprocessing.detectors.sam3d_body import SAM3DBodyWrapper
from preprocessing.pipeline.pose_image_writer import PoseImageFrameWriter, WriterConfig
from validate_pose_image_dataset import validate_raw_sam3_masks


def _touch_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"video")


def _pose_payload() -> dict[str, np.ndarray]:
    return {
        "pred_pose_raw": np.zeros((1, 266), dtype=np.float32),
        "body_pose_params": np.zeros((1, 133), dtype=np.float32),
        "hand_pose_params": np.zeros((1, 108), dtype=np.float32),
        "shape_params": np.zeros((1, 45), dtype=np.float32),
        "expr_params": np.zeros((1, 72), dtype=np.float32),
        "scale_params": np.zeros((1, 28), dtype=np.float32),
        "global_rot": np.zeros((1, 3), dtype=np.float32),
        "pred_cam_t": np.zeros((1, 3), dtype=np.float32),
        "pred_keypoints_3d": np.zeros((1, 70, 3), dtype=np.float32),
        "pred_keypoints_2d": np.zeros((1, 70, 2), dtype=np.float32),
        "mhr_model_params": np.zeros((1, 204), dtype=np.float32),
    }


def _detection_record(frame_index: int) -> dict:
    return {
        "frame_index": frame_index,
        "video_uri": "/tmp/cam01.mp4",
        "num_persons": 1,
        "persons": [{"person_id": 0, "bbox_xyxy": [1.0, 1.0, 8.0, 8.0], "bbox_score": 0.9}],
    }


def _camera() -> dict:
    return {
        "image_size": [16, 12],
        "source": "sam3d_body_predicted_intrinsic",
        "intrinsic": [[20.0, 0.0, 8.0], [0.0, 20.0, 6.0], [0.0, 0.0, 1.0]],
        "focal_length": [20.0, 20.0],
        "predicted_per_person": [{"person_id": 0, "focal_length": [20.0, 20.0]}],
    }


def test_evenly_spaced_frame_indices_are_midpoint_samples():
    assert evenly_spaced_frame_indices(100, 4) == (12, 37, 62, 87)
    assert evenly_spaced_frame_indices(3, 4) == (0, 1, 2)


def test_take_split_and_shard_are_stable():
    split = stable_take_split("take_a", seed=7, train_ratio=0.8, val_ratio=0.1)
    assert split in {"train", "val", "test"}
    assert split == stable_take_split("take_a", seed=7, train_ratio=0.8, val_ratio=0.1)
    assert stable_take_shard("take_a", 4) == stable_take_shard("take_a", 4)
    assert 0 <= stable_take_shard("take_a", 4) < 4


def test_dataset_discovers_only_complete_requested_camera_takes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    complete = tmp_path / "complete" / "frame_aligned_videos/downscaled/448"
    partial = tmp_path / "partial" / "frame_aligned_videos/downscaled/448"
    for camera in ("cam01", "cam02", "cam03", "cam04"):
        _touch_video(complete / f"{camera}.mp4")
    _touch_video(complete / "cam05.mp4")
    _touch_video(complete / "aria01_1201-1.mp4")
    for camera in ("cam01", "cam02", "cam03"):
        _touch_video(partial / f"{camera}.mp4")

    metadata = type("Metadata", (), {"frame_count": 100, "fps": 30.0})()
    monkeypatch.setattr("preprocessing.datasets.egoexo4d_local.VideoFrameReader.metadata", metadata)
    sources = list(EgoExo4DLocalDataset(tmp_path).iter_sources())

    assert len(sources) == 4
    assert {source.take_id for source in sources} == {"complete"}
    assert [source.video_id for source in sources] == ["cam01", "cam02", "cam03", "cam04"]
    assert len({source.split for source in sources}) == 1


def test_frame_local_writer_creates_regular_background_and_raw_masks(tmp_path: Path):
    writer = PoseImageFrameWriter(
        tmp_path,
        WriterConfig(background_scope="frame", render_depth=False),
    )
    video_dir = tmp_path / "take" / "cam01"
    frame = np.full((12, 16, 3), 100, dtype=np.uint8)
    background = frame.copy()
    background[2:8, 3:9] = 0
    result = writer.write_frame(
        video_dir,
        12,
        frame,
        _pose_payload(),
        _detection_record(12),
        _camera(),
        background_rgb=background,
    )
    mask = np.zeros((1, 12, 16), dtype=np.uint8)
    mask[:, 2:8, 3:9] = 1
    writer.write_raw_person_masks(
        result.frame_dir,
        masks=mask,
        union_mask=mask[0],
        boxes_xyxy=np.array([[3.0, 2.0, 9.0, 8.0]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
    )

    background_path = result.frame_dir / "background.jpg"
    assert background_path.is_file()
    assert not background_path.is_symlink()
    assert not (video_dir / "background.jpg").exists()
    assert writer.is_frame_complete(video_dir, 12, require_depth=False)
    validate_raw_sam3_masks(result.frame_dir / "raw_sam3_masks.npz", (16, 12))


def test_legacy_writer_still_requires_video_background(tmp_path: Path):
    writer = PoseImageFrameWriter(tmp_path, WriterConfig(background_scope="video"))
    video_dir = tmp_path / "take" / "cam01"
    frame = np.full((12, 16, 3), 100, dtype=np.uint8)
    writer.write_background(video_dir, frame)
    result = writer.write_frame(
        video_dir,
        1,
        frame,
        _pose_payload(),
        _detection_record(1),
        _camera(),
    )
    assert result.artifacts.background_link_path.is_symlink()
    assert writer.is_frame_complete(video_dir, 1, require_depth=False)


def test_predict_person_masks_returns_raw_union(monkeypatch: pytest.MonkeyPatch):
    wrapper = object.__new__(SAM3DBodyWrapper)
    wrapper.segmentor_score_threshold = 0.5
    masks = np.zeros((2, 6, 8), dtype=np.uint8)
    masks[0, 1:3, 1:3] = 1
    masks[1, 3:5, 4:7] = 1
    monkeypatch.setattr(
        wrapper,
        "_run_sam3_segmentor",
        lambda _frame: (
            np.array([[1, 1, 3, 3], [4, 3, 7, 5]], dtype=np.float32),
            masks,
            np.array([0.8, 0.9], dtype=np.float32),
        ),
    )

    result = wrapper.predict_person_masks(np.zeros((6, 8, 3), dtype=np.uint8))

    assert result["masks"].shape == (2, 6, 8)
    np.testing.assert_array_equal(result["union_mask"], np.any(masks > 0, axis=0).astype(np.uint8))


def test_validate_raw_masks_rejects_bad_union(tmp_path: Path):
    path = tmp_path / "raw_sam3_masks.npz"
    masks = np.ones((1, 4, 5), dtype=np.uint8)
    np.savez_compressed(
        path,
        masks=masks,
        union_mask=np.zeros((4, 5), dtype=np.uint8),
        boxes_xyxy=np.zeros((1, 4), dtype=np.float32),
        scores=np.ones((1,), dtype=np.float32),
        prompt=np.asarray("person"),
        score_threshold=np.asarray(0.5, dtype=np.float32),
        source=np.asarray("sam3_text_person_raw"),
        schema_version=np.asarray("raw_sam3_masks_v1"),
    )

    with pytest.raises(ValueError, match="union"):
        validate_raw_sam3_masks(path, (5, 4))
