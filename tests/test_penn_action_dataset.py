from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.io import savemat


def _write_sequence(
    root: Path,
    sequence_id: str,
    *,
    action: str,
    train: bool,
    visible_fraction: float,
    bbox_scale: float,
) -> None:
    frame_dir = root / "frames" / sequence_id
    frame_dir.mkdir(parents=True)
    frame_count = 5
    for frame_index in range(frame_count):
        Image.new("RGB", (80, 60), color=(frame_index * 10, 20, 30)).save(
            frame_dir / f"{frame_index + 1:06d}.jpg"
        )
    width = 40.0 * bbox_scale
    height = 50.0 * bbox_scale
    bbox = np.tile(np.array([10.0, 5.0, 10.0 + width, 5.0 + height]), (frame_count, 1))
    visibility = np.zeros((frame_count, 13), dtype=np.uint8)
    visibility.flat[: round(visibility.size * visible_fraction)] = 1
    labels_dir = root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    savemat(
        labels_dir / f"{sequence_id}.mat",
        {
            "action": {
                "bowling": "bowl",
                "push_ups": "pushup",
                "squats": "squat",
            }.get(action, action),
            "pose": "front",
            "train": 1 if train else -1,
            "bbox": bbox,
            "visibility": visibility,
            "dimensions": np.array([60, 80, frame_count]),
        },
    )


def test_penn_action_dataset_loads_and_samples_sequence(tmp_path: Path) -> None:
    from preprocessing.datasets.penn_action import PennActionDataset

    _write_sequence(
        tmp_path,
        "0001",
        action="push_ups",
        train=False,
        visible_fraction=0.8,
        bbox_scale=1.0,
    )

    sequence = next(PennActionDataset(tmp_path).iter_sequences(split="test"))

    assert sequence.action == "push_ups"
    assert sequence.image_size == (80, 60)
    assert sequence.annotation_image_size == (80, 60)
    assert sequence.num_frames == 5
    assert sequence.source_num_frames == 5
    assert sequence.dropped_tail_frames == 0
    assert sequence.sample_frame_indices(3) == (0, 2, 4)
    assert sequence.mean_visible_joint_fraction == pytest.approx(0.8, abs=0.02)


def test_penn_action_dataset_selects_high_quality_sequences(tmp_path: Path) -> None:
    from preprocessing.datasets.penn_action import PennActionDataset

    _write_sequence(
        tmp_path,
        "0001",
        action="squats",
        train=False,
        visible_fraction=0.4,
        bbox_scale=0.5,
    )
    _write_sequence(
        tmp_path,
        "0002",
        action="squats",
        train=False,
        visible_fraction=1.0,
        bbox_scale=1.0,
    )
    _write_sequence(
        tmp_path,
        "0003",
        action="squats",
        train=True,
        visible_fraction=1.0,
        bbox_scale=1.0,
    )

    selected = PennActionDataset(tmp_path).select_sequences(
        actions=["squats"],
        split="test",
        samples_per_class=1,
    )

    assert [sequence.sequence_id for sequence in selected] == ["0002"]
