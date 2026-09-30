from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from render_mesh_camera_view_report import load_evidence


def test_camera_report_requires_complete_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_evidence(tmp_path)


def test_report_exposes_oracle_warning_and_eight_view_controls():
    content = (Path(__file__).resolve().parents[1] / 'data_preprocessing/templates/mesh_camera_view_report.html').read_text()
    assert 'label oracle' in content
    assert 'ground-truth labels' in content
    assert 'label-informed per-clip selection' in content
    assert 'Play all views' in content
    assert 'zero_foreground_frames' in content
