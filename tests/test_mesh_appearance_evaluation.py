from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def evaluation():
    path = Path(__file__).resolve().parents[1] / 'scripts/evaluate_mesh_appearance.py'
    spec = importlib.util.spec_from_file_location('mesh_evaluation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_primary_score_is_strict_and_invalid_json_labels_do_not_crash():
    parse = evaluation().strict_label
    labels = ['clapping', 'eat food']
    assert parse('{"label":"clapping"}', labels) == 'clapping'
    assert parse('CLAPPING', labels) == 'clapping'
    assert parse('{"label":null}', labels) is None
    assert parse('It might be clapping or something else', labels) is None


def test_paired_interval_requires_identical_clips_and_uses_subject_clusters():
    interval = evaluation().paired_subject_interval
    gray = [{'sequence_id': str(i), 'subject': i // 2, 'correct': False} for i in range(6)]
    learned = [{**row, 'correct': True} for row in gray]
    result = interval(gray, learned)
    assert result['delta'] == 1
    assert result['ci95'] == [1, 1]
    assert result['subjects'] == 3
    with pytest.raises(ValueError, match='identical'):
        interval(gray, learned[:-1])
