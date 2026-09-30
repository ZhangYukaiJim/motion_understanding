from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def module(name, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module(name)


def manifest():
    return {'samples_per_class': 0, 'total_clips': 2, 'action_labels': ['a', 'b'],
            'clips': [{'sequence_id': 'a1', 'action': 'a'}, {'sequence_id': 'b1', 'action': 'b'}]}


@pytest.mark.parametrize('change', [
    {'samples_per_class': 5}, {'demo_subset': {'name': 'demo60'}},
    {'total_clips': 3}, {'action_labels': ['a']},
    {'clips': [{'sequence_id': 'a1', 'action': 'a'}] * 2},
])
def test_full_direct_rejects_subsets_and_inconsistent_manifests(tmp_path, monkeypatch, change):
    worker = module('run_mesh_appearance_full_direct', monkeypatch)
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({**manifest(), **change}))
    with pytest.raises(ValueError):
        worker.full_test_manifest(path)


def test_full_direct_preserves_demo_and_evaluates_only_direct(tmp_path, monkeypatch):
    worker = module('run_mesh_appearance_full_direct', monkeypatch)
    source = tmp_path / 'test.json'
    source.write_text(json.dumps(manifest()))
    original_manifest = source.read_bytes()
    best = tmp_path / 'runs/pilot/best'
    best.mkdir(parents=True)
    (best / 'best-100.ckpt').write_bytes(b'selected-checkpoint')
    (best.parent / 'COMPLETED.json').write_text(json.dumps({'steps': 1000}))
    demo = tmp_path / 'active_demo.json'
    demo.write_text(json.dumps({'name': 'demo60'}))
    original_demo = demo.read_bytes()
    config = {'output_root': str(tmp_path), 'physical_gpu': 0, 'training': {'max_steps': 1000},
              'model': {'name': 'frozen-qwen'}, 'data': {'test_manifest': str(source)}}
    original_config = copy.deepcopy(config)
    calls = []
    monkeypatch.setattr(worker, 'demo_gpu_lease', lambda cfg, pids: nullcontext())
    monkeypatch.setitem(sys.modules, 'cache_ntu_mesh_raster', SimpleNamespace(
        cache_rasters=lambda cfg, split: calls.append(('raster', cfg['physical_gpu'], split))))
    monkeypatch.setitem(sys.modules, 'evaluate_mesh_appearance', SimpleNamespace(
        evaluate=lambda cfg, ckpt, split, profile, evaluation_name=None:
        calls.append(('evaluate', split, profile, evaluation_name, cfg['data']['test_manifest']))))
    monkeypatch.setitem(sys.modules, 'render_mesh_appearance_report', SimpleNamespace(report=lambda cfg: None))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    worker.run(config, 1, [])
    assert calls == [('raster', 1, 'test'), ('evaluate', 'test', 'direct', None, str(source))]
    assert config == original_config
    assert source.read_bytes() == original_manifest
    assert demo.read_bytes() == original_demo
    contract = json.loads((tmp_path / 'full_direct_job.json').read_text())
    assert contract['profiles'] == ['direct']
    assert contract['conditions'] == ['gray', 'learned']
    assert contract['full_benchmark'] is True
    assert json.loads((tmp_path / 'pipeline_status.json').read_text())['state'] == 'complete'


@pytest.mark.parametrize('exit_code', [0, 1])
def test_full_direct_handoff_restores_original_training(tmp_path, monkeypatch, exit_code):
    supervisor = module('preempt_for_mesh_demo', monkeypatch)
    root = tmp_path / 'mesh'
    (root / 'logs').mkdir(parents=True)
    extension = tmp_path / 'extension'
    (extension / 'logs').mkdir(parents=True)
    monkeypatch.setattr(supervisor, 'EXTENSION_ROOT', extension)
    monkeypatch.setattr(supervisor, 'load_config', lambda _: {'output_root': str(root), 'python': 'mesh-python'})
    monkeypatch.setattr(supervisor, 'checkpoint_ready', lambda _: True)
    monkeypatch.setattr(supervisor, 'owned_process', lambda pid, marker: pid == 2)
    monkeypatch.setattr(supervisor.os, 'kill', lambda pid, sig: None)
    monkeypatch.setattr(supervisor.time, 'sleep', lambda _: None)
    calls = []
    def evaluate(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=exit_code)
    def resume(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(pid=123, poll=lambda: None)
    monkeypatch.setattr(supervisor.subprocess, 'run', evaluate)
    monkeypatch.setattr(supervisor.subprocess, 'Popen', resume)
    args = argparse.Namespace(config=tmp_path / 'config.yaml', queue_pid=1, launcher_pid=2,
                              checkpoint_step=9500, allow_gpu_pid=[789], workload='full-direct')
    if exit_code:
        with pytest.raises(RuntimeError):
            supervisor.run(args)
    else:
        supervisor.run(args)
    assert calls[0][1].endswith('run_mesh_appearance_full_direct.py')
    assert '--per-class' not in calls[0]
    assert calls[0][-4:] == ['--gpu', '1', '--allow-gpu-pid', '789']
    assert calls[1][-2:] == ['--section', 'training']
    state = json.loads((root / 'priority_handoff.json').read_text())
    assert state['workload'] == 'full-direct'
    assert state['evaluation_exit_code'] == exit_code
    assert state['state'] == 'original_queue_resumed'
