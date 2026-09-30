from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def script(name):
    path = Path(__file__).resolve().parents[1] / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_selection_is_balanced_deterministic_and_spreads_subjects():
    select = script('run_mesh_appearance_demo').balanced_subset
    manifest = {'action_labels': ['a', 'b'], 'clips': [
        {'sequence_id': f'{label}{subject}{i}', 'action': label, 'subject': subject}
        for label in ('a', 'b') for subject in (1, 2, 3) for i in range(4)]}
    rows = select(manifest, 3, 0)
    assert rows == select(manifest, 3, 0)
    assert [row['action'] for row in rows] == ['a', 'b'] * 3
    assert len({row['sequence_id'] for row in rows}) == 6
    assert len({row['subject'] for row in rows if row['action'] == 'a'}) == 3
    with pytest.raises(ValueError, match='Insufficient'):
        select(manifest, 13, 0)
    with pytest.raises(ValueError, match='positive'):
        select(manifest, 0, 0)


def test_checkpoint_requires_optimizer_rng_and_matching_step(tmp_path):
    module = script('preempt_for_mesh_demo')
    checkpoint = tmp_path / 'checkpoint-9000'
    checkpoint.mkdir()
    assert not module.checkpoint_ready(checkpoint, 0)
    (checkpoint / 'trainer_state.json').write_text(json.dumps({'global_step': 9000}))
    (checkpoint / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'w': 'model.safetensors'}}))
    (checkpoint / 'latest').write_text('global_step9000')
    step = checkpoint / 'global_step9000'
    step.mkdir()
    for path in [checkpoint / 'rng_state.pth', checkpoint / 'model.safetensors',
                 step / 'mp_rank_00_model_states.pt', step / 'bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt']:
        path.write_bytes(b'fixture')
    assert module.checkpoint_ready(checkpoint, 0)
    (checkpoint / 'trainer_state.json').write_text(json.dumps({'global_step': 8500}))
    assert not module.checkpoint_ready(checkpoint, 0)


@pytest.mark.parametrize('demo_exit', [0, 1])
def test_priority_resumes_original_queue_after_demo_success_or_failure(tmp_path, monkeypatch, demo_exit):
    module = script('preempt_for_mesh_demo')
    root = tmp_path / 'mesh'
    root.mkdir()
    (root / 'logs').mkdir()
    extension = tmp_path / 'extension'
    (extension / 'logs').mkdir(parents=True)
    monkeypatch.setattr(module, 'EXTENSION_ROOT', extension)
    monkeypatch.setattr(module, 'load_config', lambda _: {'output_root': str(root), 'python': 'mesh-python'})
    monkeypatch.setattr(module, 'checkpoint_ready', lambda _: True)
    monkeypatch.setattr(module, 'owned_process', lambda pid, marker: pid == 2)
    calls = []
    monkeypatch.setattr(module.os, 'kill', lambda pid, sig: calls.append(('signal', pid)))
    monkeypatch.setattr(module.time, 'sleep', lambda _: None)
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=demo_exit))
    def resume(*args, **kwargs):
        calls.append(('resume', args[0]))
        return SimpleNamespace(pid=123, poll=lambda: None)
    monkeypatch.setattr(module.subprocess, 'Popen', resume)
    args = argparse.Namespace(config=tmp_path / 'config.yaml', queue_pid=1, launcher_pid=2,
                              checkpoint_step=9000, allow_gpu_pid=[], per_class=5)
    if demo_exit:
        with pytest.raises(RuntimeError, match='Mesh demo exited'):
            module.run(args)
    else:
        module.run(args)
    assert calls[0] == ('signal', 2)
    assert calls[-1][0] == 'resume'
    assert calls[-1][1][-2:] == ['--section', 'training']
    state = json.loads((root / 'priority_handoff.json').read_text())
    assert state['state'] == 'original_queue_resumed'
    assert state['demo_exit_code'] == demo_exit
