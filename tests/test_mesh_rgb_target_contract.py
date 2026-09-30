import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from motion_understanding.utils.mesh_experiment import file_hash


def target_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('prepare_mesh_rgb_targets')


@pytest.mark.parametrize('mutation', [None, 'checksum', 'contract', 'rgb', 'raster', 'clip', 'shape', 'dtype'])
def test_target_cache_mutation_detection(tmp_path, monkeypatch, mutation):
    module = target_module(monkeypatch)
    path = tmp_path/'target.npz'
    embedding = np.zeros((2, 4), np.float32)
    valid, grid = np.ones(2, bool), np.array([[1, 4, 4], [1, 4, 4]], np.int64)
    if mutation == 'shape':
        grid = grid[:1]
    if mutation == 'dtype':
        embedding = embedding.astype(np.float64)
    np.savez(path, embedding=embedding, valid=valid, grid=grid)
    metadata = {'contract_id': 'contract', 'clip_sha256': 'clip', 'rgb_sha256': 'rgb',
                'raster_sha256': 'raster', 'sha256': file_hash(path)}
    if mutation in ('checksum', 'contract', 'rgb', 'raster', 'clip'):
        key = {'checksum': 'sha256', 'contract': 'contract_id'}.get(mutation, f'{mutation}_sha256')
        metadata[key] = 'changed'
    path.with_suffix('.json').write_text(json.dumps(metadata))
    if mutation is None:
        assert module.validate_target(path, 'contract', 'clip', 'rgb', 'raster') == metadata
    else:
        with pytest.raises(ValueError):
            module.validate_target(path, 'contract', 'clip', 'rgb', 'raster')


def test_training_target_manifest_rejects_validation_leakage(tmp_path, monkeypatch):
    module = target_module(monkeypatch)
    baseline, root = tmp_path/'baseline', tmp_path/'experiment'
    (baseline/'manifests').mkdir(parents=True)
    (root/'manifests').mkdir(parents=True)
    train = {'split': 'train', 'action_labels': ['a', 'b'], 'clips': [{'id': 'train', 'action': 'a'}]}
    val = {'split': 'val', 'action_labels': ['a', 'b'], 'clips': [{'id': 'val', 'action': 'a'}],
           'official_test_used': False}
    (baseline/'manifests/train.json').write_text(json.dumps(train))
    (root/'manifests/train_probe.json').write_text(json.dumps({**train, 'official_test_used': False}))
    (root/'manifests/val.json').write_text(json.dumps(val))
    config = {'baseline_root': str(baseline)}
    _, result = module.training_manifest(root, config)
    assert result['training_only'] and not result['official_test_used']
    train['clips'][0]['id'] = 'val'
    (baseline/'manifests/train.json').write_text(json.dumps(train))
    with pytest.raises(ValueError, match='leakage'):
        module.training_manifest(root, config)
