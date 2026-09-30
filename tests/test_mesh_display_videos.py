from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.utils.mesh_experiment import file_hash


def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('export_mesh_appearance_videos')


def fixture(tmp_path):
    config = {'output_root': str(tmp_path), 'training': {'max_steps': 1000},
              'appearance': {}, 'render': {}, 'model': {}}
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    faces = np.array([[0, 1, 2]], np.int32)
    np.savez(tmp_path / 'topology.npz', vertices=vertices, faces=faces)
    model = StaticMeshAppearance(vertices, faces)
    final = tmp_path / 'runs/pilot/final.ckpt'
    final.parent.mkdir(parents=True)
    payload = {'global_step': 1000, 'hyper_parameters': {'config': config, 'contract_id': 'pilot'},
               'state_dict': {f'appearance.{key}': value for key, value in model.state_dict().items()}}
    torch.save(payload, final)
    (final.parent / 'COMPLETED.json').write_text(json.dumps({'steps': 1000, 'contract_id': 'pilot'}))
    return config, payload


def test_final_display_requires_completed_checkpoint(tmp_path, monkeypatch):
    module = exporter(monkeypatch)
    config, payload = fixture(tmp_path)
    model, metadata = module.load_final_appearance(config)
    assert metadata['step'] == 1000
    assert next(model.parameters()).device.type == 'cpu'
    payload['global_step'] = 100
    torch.save(payload, tmp_path / 'runs/pilot/final.ckpt')
    with pytest.raises(ValueError, match='completed final'):
        module.load_final_appearance(config)


def test_preview_collection_ignores_partial_tail_and_duplicate_profiles(tmp_path, monkeypatch):
    module = exporter(monkeypatch)
    for profile in ('direct', 'fewshot'):
        folder = tmp_path / 'benchmark/selected/demo60' / profile / 'gray'
        folder.mkdir(parents=True)
        row = {'sequence_id': 'clip', 'action': 'clapping', 'video': 'old.webm'}
        (folder / 'predictions.jsonl').write_text(json.dumps(row) + '\n{"incomplete":')
    assert module.preview_clips(tmp_path) == [{'id': 'clip', 'action': 'clapping'}]


def test_export_is_resumable_and_does_not_relabel_old_predictions(tmp_path, monkeypatch):
    module = exporter(monkeypatch)
    config, _ = fixture(tmp_path)
    source = tmp_path / 'benchmark/selected/demo60/direct/gray/predictions.jsonl'
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({'sequence_id': 'clip', 'action': 'clapping', 'video': 'old.webm',
                                  'parsed_label': 'clapping'}) + '\n')
    original = source.read_bytes()
    (tmp_path / 'raster').mkdir()
    raster = tmp_path / 'raster/clip.npz'
    np.savez(raster, pixel_indices=np.arange(12, dtype=np.int32) * 4,
             vertex_ids=np.tile([0, 1, 2], (12, 1)), weights=np.tile([.2, .3, .5], (12, 1)),
             shade=np.ones(12), shape=np.array([12, 2, 2]), supersample=np.array(1))
    raster.with_suffix('.json').write_text(json.dumps({'sha256': file_hash(raster)}))
    (tmp_path / 'raster_contract.json').write_text('{}')
    calls = []
    def encode(frames, path, fps):
        calls.append((len(frames), fps))
        path.write_bytes(b'test-video')
    monkeypatch.setattr(module, '_encode_webm', encode)
    display = module.export(config)
    assert display['step'] == 1000
    assert len(display['media']) == 2
    assert [m['step'] for m in display['media']] == [None, 1000]
    assert all(m['prediction'] is None and not m['inference_performed'] for m in display['media'])
    assert calls == [(12, 3.0), (12, 3.0)]
    assert module.export(config) == display
    assert len(calls) == 2
    assert source.read_bytes() == original


def test_report_keeps_display_checkpoint_separate_from_accuracy(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('render_mesh_appearance_report')
    source = tmp_path / 'test.json'
    source.write_text(json.dumps({'action_labels': ['clapping']}))
    folder = tmp_path / 'benchmark/selected/test/direct'
    folder.mkdir(parents=True)
    summary = {'contract': {'checkpoint_sha256': 'selected'}, 'conditions': {}}
    (folder / 'summary.json').write_text(json.dumps(summary))
    (tmp_path / 'appearance_diagnostics.json').write_text(json.dumps({
        'selected': {'checkpoint_sha256': 'selected', 'step': 100},
        'final': {'checkpoint_sha256': 'final', 'step': 1000}}))
    (tmp_path / 'display_media.json').write_text(json.dumps({'step': 1000, 'checkpoint_sha256': 'final', 'media': []}))
    module.report({'output_root': str(tmp_path), 'data': {'test_manifest': str(source)}})
    data = json.loads((tmp_path / 'report/data.json').read_text())
    assert data['display']['step'] == 1000
    assert data['summaries'][0]['checkpoint_step'] == 100
    assert data['summaries'][0]['checkpoint_selection'] == 'validation_selected'
    assert json.loads((folder / 'summary.json').read_text()) == summary
    assert 'inspection' not in data and 'diagnostics' not in data
