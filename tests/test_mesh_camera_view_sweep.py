from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_mesh_camera_view_sweep import ANGLES, yaw_vertices, summarize


def test_virtual_camera_orbit_has_exact_original_and_fixed_pivot():
    vertices = np.array([[[1., 0., 3.], [0., 0., 3.]], [[-1., 1., 3.], [0., 1., 3.]]], np.float32)
    center = np.array([0., 0., 3.], np.float32)
    assert len(ANGLES) == len(set(ANGLES)) == 8 and 0 in ANGLES
    assert np.array_equal(yaw_vertices(vertices, center, 0), vertices)
    np.testing.assert_allclose(yaw_vertices(yaw_vertices(vertices, center, 90), center, -90), vertices, atol=1e-6)
    np.testing.assert_allclose(yaw_vertices(vertices, center, 180).mean((0, 1))[2], 3., atol=1e-6)
    np.testing.assert_allclose(yaw_vertices(vertices, center, 30)[:, :, 1], vertices[:, :, 1])


def test_oracle_counts_only_label_correct_views_and_paired_flips():
    manifest = {'clips': [{'id': 'a', 'action': 'wave'}, {'id': 'b', 'action': 'hug'}]}
    rows = []
    for angle in ANGLES:
        for clip in manifest['clips']:
            label = ('hug' if clip['id'] == 'a' else 'wave') if angle == 0 else (
                clip['action'] if (angle == 30 and clip['id'] == 'a') or (angle == -30 and clip['id'] == 'b') else 'other')
            rows.append({'sequence_id': clip['id'], 'yaw_degrees': angle, 'action': clip['action'],
                        'parsed_label': label, 'correct': label == clip['action'],
                        'visible_fraction': .1, 'zero_foreground_frames': 0})
    result = summarize(rows, manifest)
    assert result['original_correct'] == 0
    assert result['oracle_any_correct'] == 2
    assert result['best_fixed_view_correct'] == 1
    assert result['rescued_by_oracle'] == 2
    assert result['per_view']['30']['incorrect_to_correct'] == 1
    assert result['per_view']['0']['changed_predictions_vs_original'] == 0
    with pytest.raises(ValueError, match='Missing or duplicate'):
        summarize(rows[:-1], manifest)
