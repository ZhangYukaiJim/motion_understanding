import importlib
from pathlib import Path


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('finalize_mesh_accuracy_plan')


def test_percent_and_metric_extractors(monkeypatch):
    value = module(monkeypatch)
    direct = {'conditions': {'x': {'free_generation': {'correct': 3, 'total': 4}}}}
    candidate = {'conditions': {'x': {'candidate_likelihood': {'correct': 2, 'total': 4}}}}
    assert value.direct_count(direct, 'x') == (3, 4)
    assert value.candidate_count(candidate, 'x') == (2, 4)
    assert value.percent((3, 4)) == '3/4 (75.00%)'


def test_required_artifacts_remain_under_output_root(tmp_path, monkeypatch):
    value = module(monkeypatch)
    assert all(tmp_path in path.parents for path in value.required_artifacts(tmp_path).values())
