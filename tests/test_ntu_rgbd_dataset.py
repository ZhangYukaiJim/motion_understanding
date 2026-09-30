from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


PREPROCESSING_SRC = Path(__file__).resolve().parents[1] / "data_preprocessing" / "src"
if str(PREPROCESSING_SRC) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_SRC))

from preprocessing.datasets.ntu_rgbd import (  # noqa: E402
    NTURGBDDataset,
    NTUSampleId,
    action_ids_for_split,
    load_official_missing_skeleton_ids,
    load_ntu_skeleton,
)


def _write_skeleton(path: Path, *, frames: int = 2, bodies: int = 1) -> None:
    lines = [str(frames)]
    for frame_index in range(frames):
        lines.append(str(bodies))
        for body_index in range(bodies):
            lines.append(f"{100 + body_index} 0 0 0 0 0 0 0 2 0")
            lines.append("25")
            for joint_index in range(25):
                x = float(joint_index) / 10.0
                color_x = 100.0 + joint_index + frame_index
                color_y = 200.0 + joint_index + body_index
                lines.append(
                    f"{x} 0 2 0 0 {color_x} {color_y} 1 0 0 0 2"
                )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_sample_id_and_split_preset() -> None:
    sample = NTUSampleId.parse("S001C002P003R002A041")

    assert sample.setup == 1
    assert sample.camera == 2
    assert sample.subject == 3
    assert sample.action == 41
    assert action_ids_for_split("ntu60_48_cs") == (
        4, 6, 10, 13, 16, 41, 43, 48, 52, 57, 59, 60
    )


def test_large_track_ids_do_not_pass_through_float(tmp_path):
    path = tmp_path / 'large.skeleton'
    _write_skeleton(path, bodies=2)
    text = path.read_text().replace('100 0 0', '72057594037929497 0 0').replace('101 0 0', '72057594037929498 0 0')
    path.write_text(text)
    data = load_ntu_skeleton(path)
    assert data.body_ids[0].tolist() == [72057594037929497, 72057594037929498]


def test_official_missing_skeleton_list_is_complete() -> None:
    missing = load_official_missing_skeleton_ids()

    assert len(missing) == 302
    assert "S004C002P020R001A004" in missing
    assert "S017C003P020R001A059" in missing


def test_load_skeleton_tracks_two_people_and_color_bboxes(tmp_path: Path) -> None:
    skeleton_path = tmp_path / "S001C001P003R001A052.skeleton"
    _write_skeleton(skeleton_path, bodies=2)

    skeleton = load_ntu_skeleton(skeleton_path)
    boxes = skeleton.bboxes_xyxy(
        1,
        image_size=(1920, 1080),
        padding_fraction=0.0,
    )

    assert skeleton.positions_3d.shape == (2, 2, 25, 3)
    assert skeleton.valid_bodies.all()
    np.testing.assert_allclose(boxes[0], [101.0, 200.0, 125.0, 224.0])
    np.testing.assert_allclose(boxes[1], [101.0, 201.0, 125.0, 225.0])


def test_dataset_pairs_rgb_suffix_and_cross_subject_split(tmp_path: Path) -> None:
    rgb_root = tmp_path / "rgb"
    skeleton_root = tmp_path / "skeleton"
    rgb_root.mkdir()
    skeleton_root.mkdir()
    sample_id = "S001C001P003R001A041"
    (rgb_root / f"{sample_id}_rgb.avi").touch()
    _write_skeleton(skeleton_root / f"{sample_id}.skeleton")

    dataset = NTURGBDDataset(rgb_root=rgb_root, skeleton_root=skeleton_root)
    sequences = list(dataset.iter_sequences(action_ids=[41], split="test"))

    assert len(sequences) == 1
    assert sequences[0].sequence_id == sample_id
    assert sequences[0].action == "sneezing/cough"
    assert sequences[0].rgb_path.name.endswith("_rgb.avi")
