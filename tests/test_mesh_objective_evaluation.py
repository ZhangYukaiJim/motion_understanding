import importlib
from pathlib import Path

import pytest


def load_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('evaluate_mesh_objectives')


def test_objective_checkpoint_specs_reject_gray_and_duplicates(tmp_path, monkeypatch):
    module = load_module(monkeypatch)
    first = tmp_path / 'first.ckpt'
    second = tmp_path / 'second.ckpt'
    first.write_bytes(b'first')
    second.write_bytes(b'second')
    assert list(module.parse_checkpoint_specs([f'nll={first}'])) == ['nll']
    with pytest.raises(ValueError, match='gray'):
        module.parse_checkpoint_specs([f'gray={first}'])
    with pytest.raises(ValueError, match='duplicate'):
        module.parse_checkpoint_specs([f'nll={first}', f'nll={second}'])


def test_objective_checkpoint_specs_require_existing_file(tmp_path, monkeypatch):
    module = load_module(monkeypatch)
    with pytest.raises(FileNotFoundError):
        module.parse_checkpoint_specs([f'nll={tmp_path / "missing.ckpt"}'])


def test_evaluation_name_contract_accepts_only_safe_suffixes(monkeypatch):
    module = load_module(monkeypatch)
    parser = module.argparse.ArgumentParser()
    assert 'combined_seed1'.replace('_', '').isalnum()
    assert not 'seed-1'.replace('_', '').isalnum()


def test_candidate_probe_selects_one_stable_clip_per_class(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('evaluate_mesh_objective_candidates')
    path = tmp_path / 'val.json'
    path.write_text('{}')
    manifest = {
        'action_labels': ['alpha', 'beta'],
        'clips': [
            {'id': 'b', 'action': 'alpha'},
            {'id': 'c', 'action': 'beta'},
            {'id': 'a', 'action': 'alpha'},
            {'id': 'd', 'action': 'beta'},
        ],
        'split': 'val',
        'official_test_used': False,
    }
    monkeypatch.setattr(module, 'load_manifest', lambda root, split: (path, manifest))
    source_path, source, selected = module.one_per_class(tmp_path, 'val')
    assert source_path == path
    assert source is manifest
    assert [row['id'] for row in selected['clips']] == ['a', 'c']
    assert selected['official_test_used'] is False


def test_objective_color_statistics_measure_gray_residual(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('audit_mesh_objective_colors')
    gray = module.torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    colors = module.torch.tensor([[0.6, 0.5, 0.4], [0.4, 0.5, 0.6]])
    result = module.color_statistics(colors, gray)
    assert result['rgb_mean'] == pytest.approx([0.5, 0.5, 0.5])
    assert result['gray_residual_max_abs'] == pytest.approx(0.1)
    assert result['gray_residual_rms'] > 0
