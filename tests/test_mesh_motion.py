from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from motion_understanding.data.mesh_motion import associate_tracks, speed_rgb, vertex_speeds

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data_preprocessing/src'))
from preprocessing.datasets.ntu_rgbd import NTUSkeletonData  # noqa: E402


def test_box_matching_uses_identity_not_array_order():
    xy = np.array([[[[10, 10], [20, 20], [15, 15], [18, 18]],
                    [[40, 40], [50, 50], [45, 45], [48, 48]]]], np.float32)
    tracks = np.array([[72057594037929497, 72057594037929498]], np.int64)
    skeleton = NTUSkeletonData(np.zeros((1, 2, 4, 3)), xy, np.ones((1, 2, 4)), tracks, np.ones((1, 2), bool))
    boxes = skeleton.bboxes_xyxy(0, image_size=(100, 100), padding_fraction=0)
    ids, audit = associate_tracks(skeleton, 0, boxes[::-1], (100, 100), padding=0)
    assert ids.tolist() == tracks[0, ::-1].tolist()
    assert audit['unmatched'] == 0
    _, failed = associate_tracks(skeleton, 0, boxes + 10, (100, 100), padding=0)
    assert failed['unmatched'] == 2


def test_velocity_is_time_and_identity_aware_and_preserves_translation():
    first = np.zeros((2, 3, 3), np.float32)
    first[1] = 10
    second = first[::-1].copy()
    second[0, :, 0] += 2
    second[1, :, 0] += 1
    values, valid = vertex_speeds([first, second], [np.array([101, 102]), np.array([102, 101])], [0., .5])
    np.testing.assert_array_equal(valid[0], [False, False])
    np.testing.assert_allclose(values[1], [[4, 4, 4], [2, 2, 2]])
    np.testing.assert_array_equal(valid[1], [True, True])


def test_missing_or_reappearing_people_and_duplicate_timestamps_are_invalid():
    one = np.ones((1, 3, 3), np.float32)
    empty = np.empty((0, 3, 3), np.float32)
    speeds, valid = vertex_speeds([one, one*2, empty, one*5, one*6],
                                 [[1], [1], [], [1], [1]], [0., 0., 1., 2., 3.])
    assert not valid[0].any()
    assert not valid[1].any()
    assert not valid[2].any()
    assert not valid[3].any()
    assert valid[4].all()
    gray = torch.tensor([.62, .65, .68]).expand(3, 3)
    colors = speed_rgb(np.stack([speeds[0], speeds[1], speeds[3], speeds[4]]),
                       np.stack([valid[0], valid[1], valid[3], valid[4]]), gray, 2.)
    torch.testing.assert_close(colors[:3], gray.expand(3, 1, 3, 3))
    assert not torch.equal(colors[-1, 0], gray)
    with pytest.raises(ValueError, match='nondecreasing'):
        vertex_speeds([one, one], [[1], [1]], [1., 0.])


def test_frame_palette_duplicates_have_identical_timestamp_color(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_mesh_phase2_handcrafted import palettes
    vertices = np.array([[-.5, 0, 0], [.5, .8, 0], [0, 1.7, 0]], np.float32)
    result = palettes(vertices, np.array([0., .5, .5, 2.]), torch.full((3, 3), .65))
    for colors in result.values():
        assert colors.shape == (4, 3, 3) and torch.isfinite(colors).all()
    torch.testing.assert_close(result['temporal_hue'][1], result['temporal_hue'][2])
