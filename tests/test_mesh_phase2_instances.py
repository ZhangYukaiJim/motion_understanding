import importlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from motion_understanding.rendering.dynamic_mesh import render_instance_colors
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint


@pytest.fixture
def phase2(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('run_mesh_phase2_instances')


@pytest.fixture
def fixture_inputs(tmp_path):
    features = {
        'speed': np.zeros((3, 2, 3), np.float32),
        'speed_valid': np.array([[False, False], [True, True], [False, False]]),
        'timestamps': np.array([0., .5, .5], np.float64),
        'person_counts': np.array([2, 2, 1], np.int32),
    }
    features['speed'][1, 1] = 2.
    cache = {
        'version': np.array(2, np.int32), 'shape': np.array([3, 2, 2], np.int32),
        'supersample': np.array(1, np.int32),
        'pixel_indices': np.array([0, 1, 4, 5, 8], np.int32),
        'instance_ids': np.array([0, 1, 0, 1, 0], np.int32),
        'vertex_ids': np.tile(np.array([0, 1, 2], np.int32), (5, 1)),
        'weights': np.full((5, 3), 1/3, np.float16), 'shade': np.ones(5, np.float16),
    }
    feature_root, raster_root = tmp_path/'motion_features_v1', tmp_path/'motion_rasters_v2'
    feature_contract = {'version': 1}
    atomic_json(feature_root/'contract.json', feature_contract)
    raster_contract = {'version': 2, 'parent_feature_contract_sha256': file_hash(feature_root/'contract.json')}
    atomic_json(raster_root/'contract.json', raster_contract)
    markers = {}
    for kind, root, contract, arrays in [('features', feature_root, feature_contract, features),
                                        ('rasters', raster_root, raster_contract, cache)]:
        path = root/kind/'fixture.npz'
        path.parent.mkdir(parents=True)
        np.savez_compressed(path, **arrays)
        marker = {'contract_id': fingerprint(contract), 'sha256': file_hash(path)}
        if kind == 'rasters':
            marker.update(exact_gray_parity=True, features_sha256=markers['features']['sha256'])
        atomic_json(path.with_suffix('.json'), marker)
        markers[kind] = marker
    manifest = {'split': 'train', 'official_test_used': False, 'action_labels': ['a', 'b'],
                'clips': [{'id': 'fixture', 'subject': 1, 'action': 'a'}]}
    vertices = np.array([[-.5, 0, 0], [0, .7, 0], [.5, 1, 0]], np.float32)
    gray = torch.tensor([.62, .65, .68]).expand(3, 3)
    return SimpleNamespace(root=tmp_path, features=features, cache=cache, manifest=manifest,
                           vertices=vertices, tables={'gray': gray, 'static100': gray+.01, 'static1000': gray-.02})


def test_instance_loader_and_all_appearances_preserve_contract(phase2, fixture_inputs):
    f = fixture_inputs
    source = phase2.InstanceInputs(f.root, f.manifest)
    features, cache = source.load('fixture', 'cpu')
    assert set(features) == {'speed', 'speed_valid', 'timestamps', 'person_counts'}
    images = {}
    for condition in phase2.CONDITIONS:
        colors = phase2.appearance(condition, f.tables, f.vertices, features, 2.)
        assert colors.shape == (3, 2, 3, 3)
        assert colors.dtype == f.tables['gray'].dtype
        images[condition] = render_instance_colors(colors, cache)
        assert torch.isfinite(images[condition]).all()
        if condition in f.tables:
            assert torch.equal(images[condition], render_colors(f.tables[condition], cache))
    speed = phase2.appearance('speed', f.tables, f.vertices, features, 2.)
    assert torch.equal(speed[0], f.tables['gray'].expand(2, 3, 3))
    assert torch.equal(speed[2], f.tables['gray'].expand(2, 3, 3))
    assert not torch.equal(speed[1, 0], speed[1, 1])
    temporal = phase2.appearance('temporal_hue', f.tables, f.vertices, features, 2.)
    assert torch.equal(temporal[1], temporal[2])
    with pytest.raises(ValueError, match='outside the frozen'):
        source.load('other', 'cpu')
    with pytest.raises(ValueError, match='Unknown appearance'):
        phase2.appearance('rgb', f.tables, f.vertices, features, 2.)


@pytest.mark.parametrize('field,value,match', [
    ('sha256', 'changed', 'Invalid rasters cache'),
    ('contract_id', 'changed', 'Invalid rasters cache'),
    ('exact_gray_parity', False, 'Gray parity'),
    ('features_sha256', 'changed', 'same fit'),
])
def test_loader_rejects_incompatible_cache_markers(phase2, fixture_inputs, field, value, match):
    f = fixture_inputs
    path = f.root/'motion_rasters_v2/rasters/fixture.json'
    marker = json.loads(path.read_text())
    atomic_json(path, {**marker, field: value})
    with pytest.raises(ValueError, match=match):
        phase2.InstanceInputs(f.root, f.manifest)


def test_loader_rejects_changed_parent_contract_and_duplicate_ids(phase2, fixture_inputs):
    f = fixture_inputs
    with pytest.raises(ValueError, match='Duplicate input'):
        phase2.InstanceInputs(f.root, {**f.manifest, 'clips': f.manifest['clips']*2})
    atomic_json(f.root/'motion_features_v1/contract.json', {'version': 99})
    with pytest.raises(ValueError, match='current motion feature contract'):
        phase2.InstanceInputs(f.root, f.manifest)


@pytest.mark.parametrize('bad', ['nonfinite', 'time', 'validity', 'absent', 'duplicate', 'bounds', 'version'])
def test_validation_fails_before_rendering_abnormal_inputs(phase2, fixture_inputs, bad):
    f = fixture_inputs
    if bad == 'nonfinite':
        f.features['speed'][1, 0, 0] = np.nan
    elif bad == 'time':
        f.features['timestamps'][2] = -.1
    elif bad == 'validity':
        f.features['speed_valid'][2, 1] = True
    elif bad == 'absent':
        f.cache['instance_ids'][-1] = 1
    elif bad == 'duplicate':
        f.cache['pixel_indices'][1] = 0
    elif bad == 'bounds':
        f.cache['pixel_indices'][-1] = 12
    else:
        f.cache['version'] = np.array(1, np.int32)
    with pytest.raises(ValueError):
        phase2.validate_inputs(f.features, f.cache)


def test_prompt_profiles_keep_the_original_direct_prompt(phase2):
    labels = ['drink water', 'shaking hands']
    direct = phase2.prompt_for(labels, 'direct')
    assert direct == phase2.direct_prompt(labels)
    assert phase2.prompt_for(labels, 'encoding') == direct + phase2.ENCODING_NOTE
    with pytest.raises(ValueError, match='Unknown prompt profile'):
        phase2.prompt_for(labels, 'other')


def test_resume_refuses_source_prompt_or_manifest_changes(phase2, tmp_path):
    path = tmp_path/'contract.json'
    signature = {'source_sha256': {'renderer': 'old'}, 'prompt': 'direct', 'manifest_sha256': 'fixed'}
    phase2.save_contract(path, signature, {'command': 'first'})
    original = path.read_bytes()
    phase2.save_contract(path, signature, {'command': 'resumed'})
    assert path.read_bytes() == original
    for field in signature:
        with pytest.raises(ValueError, match='Changed evaluation contract'):
            phase2.save_contract(path, {**signature, field: 'changed'}, {})
    assert 'src/motion_understanding/rendering/fixed_mesh.py' in phase2.CRITICAL_SOURCES
    assert 'scripts/run_mesh_accuracy.py' in phase2.CRITICAL_SOURCES
    assert 'scripts/mesh_phase1_measurements.py' in phase2.CRITICAL_SOURCES


@pytest.mark.parametrize('bad', [None, 'tail', 'duplicate', 'action', 'subject', 'profile', 'parsed_label', 'correct'])
def test_prediction_resume_validates_content(phase2, fixture_inputs, bad):
    f = fixture_inputs
    path = f.root/'predictions.jsonl'
    row = {'sequence_id': 'fixture', 'action': 'a', 'subject': 1, 'profile': 'direct',
           'condition': 'gray', 'response': '{"label":"a"}', 'parsed_label': 'a', 'correct': True}
    if bad in ('action', 'subject', 'profile', 'parsed_label', 'correct'):
        row[bad] = 'changed'
    text = json.dumps(row) + '\n'
    if bad == 'tail':
        text = text.rstrip('\n')
    elif bad == 'duplicate':
        text *= 2
    path.write_text(text)
    if bad:
        with pytest.raises(ValueError):
            phase2.load_predictions(path, f.manifest, 'gray', 'direct')
    else:
        assert phase2.load_predictions(path, f.manifest, 'gray', 'direct') == [row]
        with pytest.raises(ValueError, match='candidate scores'):
            phase2.load_predictions(path, f.manifest, 'gray', 'direct', candidates=True)


def test_end_to_end_cpu_fixture_and_idempotent_resume(phase2, fixture_inputs, monkeypatch):
    f = fixture_inputs
    manifest_path = f.root/'manifests/train_probe.json'
    atomic_json(manifest_path, f.manifest)
    atomic_json(f.root/'motion_features_v1/speed_normalization.json', {
        'training_only': True, 'source_manifest_sha256': file_hash(manifest_path), 'scale_m_per_second': 2.})
    np.savez(f.root/'topology.npz', vertices=f.vertices)
    checkpoint = f.root/'checkpoint.json'
    atomic_json(checkpoint, {'test_fixture': True})
    atomic_json(f.root/'config.json', {'seed': 0, 'model': {}, 'baseline_root': str(f.root),
        'selected_checkpoint': str(checkpoint), 'final_checkpoint': str(checkpoint),
        'evaluation': {'max_new_tokens': 192}})
    monkeypatch.setattr(phase2.sys, 'argv', ['run_mesh_phase2_instances.py', '--root', str(f.root),
                        '--split', 'train_probe', '--gpu', '1'])
    monkeypatch.setattr(phase2, 'code_provenance', lambda: {
        'source_sha256': dict.fromkeys(phase2.CRITICAL_SOURCES, 'fixture')})
    monkeypatch.setattr(phase2, 'demo_gpu_lease', lambda *a, **k: nullcontext())
    monkeypatch.setattr(phase2, 'controls', lambda config: (f.tables, {}, f.vertices, []))
    monkeypatch.setattr(phase2.torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(phase2.torch.cuda, 'max_memory_allocated', lambda: 0)
    calls = []
    class Host:
        device = 'cpu'

        def __init__(self, config):
            pass

        def generate(self, images, prompt, max_new_tokens):
            assert images.shape == (3, 3, 2, 2)
            assert prompt == phase2.direct_prompt(f.manifest['action_labels'])
            assert max_new_tokens == 192
            calls.append(images)
            return '{"label":"a"}'

        def assert_frozen(self):
            pass

    monkeypatch.setattr(phase2, 'QwenCandidateAction', Host)
    phase2.main()
    assert len(calls) == len(phase2.CONDITIONS)
    folder = f.root/'phase2/instances_train_probe_direct_v1'
    summary = json.loads((folder/'summary.json').read_text())
    assert summary['complete'] and not summary['test_evaluation'] and not summary['automatic_skeletonllm_resume']
    assert set(summary['conditions']) == set(phase2.CONDITIONS)
    assert all(value['free_generation']['correct'] == 1 for value in summary['conditions'].values())
    phase2.main()
    assert len(calls) == len(phase2.CONDITIONS)


def test_phase1_full48_manifest_keeps_tiny_clip_ids(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('evaluate_mesh_phase1_full48')
    full = {'action_labels': ['a', 'b', 'c'], 'clips': [{'id': 'x'}, {'id': 'y'}],
            '_source_sha256': 'full'}
    tiny = {'action_labels': ['a'], 'clips': [{'id': 'x', 'action': 'a'}],
            '_source_sha256': 'tiny'}
    result = module.verification_manifest(full, tiny)
    assert result['action_labels'] == ['a', 'b', 'c']
    assert result['clips'] == tiny['clips']
    assert result['training_only'] and not result['official_test_used']
    with pytest.raises(ValueError, match='subset'):
        module.verification_manifest(full, {**tiny, 'action_labels': ['unknown']})
