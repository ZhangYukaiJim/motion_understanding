import importlib
import json
from pathlib import Path

import pytest


def report_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('render_mesh_phase1_extended_report')


def test_report_requires_exact_training_prompt(tmp_path, monkeypatch):
    report = report_module(monkeypatch)
    (tmp_path / 'summary.json').write_text(json.dumps({'complete': True, 'evaluation_prompt': 'JSON'}))
    with pytest.raises(ValueError, match='prompt mismatch'):
        report.read_point(tmp_path, 'learned', 1000, [], 'raw action')


def test_report_rejects_duplicate_or_wrong_prompt_predictions(tmp_path, monkeypatch):
    report = report_module(monkeypatch)
    path = tmp_path / 'predictions.jsonl'
    row = {'sequence_id': 'a', 'prompt_mode': 'training'}
    path.write_text(json.dumps(row) + '\n' + json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='duplicate'):
        report.read_predictions(path, [{'id': 'a'}])
    path.write_text(json.dumps({**row, 'prompt_mode': 'direct_json'}) + '\n')
    with pytest.raises(ValueError, match='training prompt'):
        report.read_predictions(path, [{'id': 'a'}])


def test_report_exposes_checkpoint_and_scope_without_frame_grid():
    template = (Path(__file__).resolve().parents[1] / 'data_preprocessing/templates/mesh_phase1_extended.html').read_text()
    assert 'Exact Training and Evaluation Prompt' in template
    assert 'Identity-conditioned colors are not a deployable' in template
    assert 'Promise.allSettled' in template
    assert 'frame1' not in template
    assert 'Appearance Audit' not in template


def test_report_supports_per_vertex_checkpoint_loading():
    source = (Path(__file__).resolve().parents[1] / 'scripts/render_mesh_phase1_extended_report.py').read_text()
    assert "elif run['kind'] == 'per_vertex'" in source
    assert "model(index) if run['kind'] in ('per_clip', 'per_vertex')" in source
    template = (Path(__file__).resolve().parents[1] / 'data_preprocessing/templates/mesh_phase1_extended.html').read_text()
    assert 'per-vertex trials learn independent RGB logits' in template
    assert "runs.length+' / '+runs.length" in template
