from __future__ import annotations

import pickle
from pathlib import Path
import runpy

import numpy as np
import pytest

from motion_understanding.data.mmfi_smpl import (
    display_camera,
    export_summary,
    load_export,
    sample_window,
    smpl_parameters,
    apply_display_camera,
)


def export(frames=5):
    return {
        "meta": {"num_tested_sequences": 1},
        "sequences": [
            {
                "seq_idx": 8,
                "action": "A02",
                "pred_pose": np.zeros((frames, 69), np.float32),
                "pred_global_orient": np.zeros((frames, 3), np.float32),
                "pred_translation": np.zeros((frames, 3), np.float32),
                "pred_beta": np.zeros((1, 10), np.float32),
                "predicted_keypoints": np.zeros((frames, 17, 3), np.float32),
            }
        ],
    }


def save(tmp_path, data):
    path = tmp_path / "export.pkl"
    path.write_bytes(pickle.dumps(data, protocol=4))
    return path


def test_numpy_export_preserves_array_values_and_metadata(tmp_path):
    data = export()
    data["sequences"][0]["pred_translation"][:, 2] = np.arange(5)
    loaded = load_export(save(tmp_path, data))
    np.testing.assert_array_equal(
        loaded["sequences"][0]["pred_translation"],
        data["sequences"][0]["pred_translation"],
    )
    summary = export_summary(loaded)
    assert summary["total_frames"] == 5
    assert summary["action_counts"] == {"A02": 1}
    assert summary["source_fps"] is None


def test_pickle_callable_is_rejected_before_execution(tmp_path):
    target = tmp_path / "must_not_exist"

    class Payload:
        def __reduce__(self):
            return eval, (f"open({str(target)!r}, 'w').close()",)

    with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
        load_export(save(tmp_path, Payload()))
    assert not target.exists()


@pytest.mark.parametrize("problem", ["shape", "nan", "duplicate", "count"])
def test_invalid_exports_fail_without_geometry_fallback(tmp_path, problem):
    data = export()
    if problem == "shape":
        data["sequences"][0]["pred_pose"] = np.zeros((5, 72), np.float32)
    elif problem == "nan":
        data["sequences"][0]["pred_translation"][0, 0] = np.nan
    elif problem == "duplicate":
        data["sequences"] *= 2
    elif problem == "count":
        data["meta"]["num_tested_sequences"] = 2
    with pytest.raises(ValueError):
        load_export(save(tmp_path, data))


def test_fixed_camera_keeps_all_frames_in_bounds_and_preserves_motion():
    vertices = np.array(
        [
            [[-1, -1, 3], [1, 1, 4], [0, 1, 2]],
            [[2, -1, 4], [4, 1, 5], [3, 1, 3]],
        ],
        np.float32,
    )
    camera_vertices, intrinsic, info = display_camera(vertices, size=512)
    assert np.all(camera_vertices[..., 2] > 0.05)
    projected = camera_vertices @ intrinsic.T
    projected = projected[..., :2] / projected[..., 2:]
    assert projected.min() >= 512 * info["margin"] - 1e-4
    assert projected.max() <= 512 * (1 - info["margin"]) + 1e-4
    np.testing.assert_allclose(
        camera_vertices[1] - camera_vertices[0],
        (vertices[1] - vertices[0]) * [1, -1, -1],
        atol=1e-6,
    )
    # Source up must project upward on the image.
    assert camera_vertices[0, 1, 1] < camera_vertices[0, 0, 1]


def test_half_turn_view_preserves_handedness_and_body_motion():
    vertices = np.array(
        [
            [[-1, -1, 3], [1, 1, 4], [0, 1, 2]],
            [[2, -1, 4], [4, 1, 5], [3, 1, 3]],
        ],
        np.float32,
    )
    original, _, _ = display_camera(vertices)
    turned, intrinsic, info = display_camera(vertices, yaw_degrees=180)
    rotation = np.array(info["source_to_camera_rotation_matrix"])
    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-6)
    np.testing.assert_allclose(turned[..., 0], -original[..., 0], atol=1e-6)
    np.testing.assert_allclose(turned[..., 1], original[..., 1], atol=1e-6)
    np.testing.assert_allclose(
        turned[1] - turned[0], (vertices[1] - vertices[0]) @ rotation.T, atol=1e-6
    )
    projected = turned @ intrinsic.T
    projected = projected[..., :2] / projected[..., 2:]
    assert projected.min() >= 512 * info["margin"] - 1e-4
    assert projected.max() <= 512 * (1 - info["margin"]) + 1e-4


def test_sequence_numbers_resolve_original_ids_not_exported_list_positions():
    select = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/demo_mmfi_mesh_caption.py")
    )["select_sequences"]
    sequences = [{"seq_number_1based": n} for n in [29, 48, 58, 116]]
    assert select(sequences, 3, numbers=[48, 58, 116]) == [1, 2, 3]
    with pytest.raises(ValueError, match="0 matches"):
        select(sequences, 1, numbers=[49])
    with pytest.raises(ValueError, match="unique"):
        select(sequences, 2, numbers=[48, 48])


def test_first_twelve_seconds_sample_once_per_second_on_ten_fps_timeline():
    count, indices, times = sample_window(297, 10, 12, 1)
    assert count == 120
    assert indices.tolist() == list(range(0, 120, 10))
    assert times == list(range(12))
    assert 120 not in indices


@pytest.mark.parametrize(
    "rates", [(10, 30, 1), (10, 12, 11), (10, 0, 1), (10, 12, float("nan"))]
)
def test_unavailable_or_invalid_sample_window_fails(rates):
    with pytest.raises(ValueError):
        sample_window(297, *rates)


def test_gt_parameters_are_selected_explicitly_and_never_fallback():
    sequence = export()["sequences"][0]
    for name in ["pose", "global_orient", "translation", "beta"]:
        sequence[f"gt_{name}"] = np.ones_like(sequence[f"pred_{name}"])
    assert np.all(smpl_parameters(sequence, "gt")["pose"] == 1)
    assert np.all(smpl_parameters(sequence, "pred")["pose"] == 0)
    del sequence["gt_beta"]
    with pytest.raises(ValueError, match="gt_beta"):
        smpl_parameters(sequence, "gt")


def test_saved_camera_reproduces_original_transform_without_refitting():
    vertices = np.array([[[0, 1, 2], [1, 0, 3], [0, -1, 4]]], dtype=np.float32)
    expected, _, camera = display_camera(vertices, yaw_degrees=180)
    np.testing.assert_array_equal(apply_display_camera(vertices, camera), expected)
    displaced = vertices + [0.1, 0.2, 0.05]
    transformed = apply_display_camera(displaced, camera)
    displacement = (
        np.array([0.1, 0.2, 0.05])
        @ np.array(camera["source_to_camera_rotation_matrix"]).T
    )
    np.testing.assert_allclose(
        transformed - expected, np.broadcast_to(displacement, expected.shape), atol=1e-6
    )
