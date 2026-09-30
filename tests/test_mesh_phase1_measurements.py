import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def measurements(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('mesh_phase1_measurements')


class Host:
    device = torch.device('cpu')

    def __init__(self):
        self.checkpoint_layers = [SimpleNamespace(training=True), SimpleNamespace(training=False)]

    def loss(self, images, label, labels):
        return images.square().mean()

    def generate(self, images, prompt, max_new_tokens=192):
        # Mirror the existing frozen host's flag change during generation.
        for layer in self.checkpoint_layers:
            layer.training = True
        return '{"label":"a"}'

    def assert_frozen(self):
        pass


def dataset():
    cache = {'vertex_ids': torch.tensor([[0, 1, 2]]), 'weights': torch.tensor([[.2, .3, .5]]),
             'shade': torch.tensor([.8]), 'pixel_indices': torch.tensor([0]),
             'shape': torch.tensor([1, 2, 2]), 'supersample': torch.tensor(1)}
    return [{'record': {'id': str(i), 'action': 'a', 'subject': i}, 'cache': cache} for i in range(2)]


def test_fixed_measurement_restores_modes_and_measures_pixels(tmp_path, monkeypatch):
    module = measurements(monkeypatch)
    host = Host()
    gray = torch.full((3, 3), .6)
    result = module.measure(host, dataset(), ['a', 'b'],
                            {'gray': lambda row: gray, 'learned': lambda row: gray + .1},
                            tmp_path, gray, previews=True)
    assert result['conditions']['gray']['free_generation']['accuracy'] == 1
    assert result['conditions']['learned']['matched_mean_target_nll'] > result['conditions']['gray']['matched_mean_target_nll']
    assert [layer.training for layer in host.checkpoint_layers] == [True, False]
    assert (tmp_path / 'previews/learned/0.png').is_file()
    with pytest.raises(RuntimeError, match='already exists'):
        module.measure(host, dataset(), ['a', 'b'], {}, tmp_path, gray)


def test_training_prompt_matches_loss_prompt_and_rejects_json(tmp_path, monkeypatch):
    module = measurements(monkeypatch)
    from motion_understanding.models.frozen_qwen_action import action_prompt
    host = Host()
    seen = []
    def generate(images, prompt, max_new_tokens):
        seen.append(prompt)
        return 'a'
    host.generate = generate
    gray = torch.full((3, 3), .6)
    result = module.measure(host, dataset(), ['a', 'b'], {'learned': lambda row: gray + .1},
                            tmp_path / 'raw', gray, prompt_mode='training')
    assert seen == [action_prompt(['a', 'b'])] * 2
    assert result['prompt_matches_training']
    assert result['conditions']['learned']['free_generation']['accuracy'] == 1
    import json
    record = json.loads((tmp_path / 'raw/learned/predictions.jsonl').read_text().splitlines()[0])
    assert record['foreground_pixel_delta_rms'] == pytest.approx(.08)
    assert record['foreground_pixel_delta_rms'] > record['pixel_delta_rms']
    host.generate = lambda *args, **kwargs: '{"label":"a"}'
    result = module.measure(host, dataset(), ['a', 'b'], {'gray': lambda row: gray},
                            tmp_path / 'json', gray, prompt_mode='training')
    assert result['conditions']['gray']['free_generation']['accuracy'] == 0


def test_probe_is_optimizer_boundary_only_and_restores_on_error(tmp_path, monkeypatch):
    module = measurements(monkeypatch)
    from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    config = {'appearance': {'gray': [.6, .6, .6]}, 'training': {'grid_bins': 2}}
    model = MeshOverfitModule(vertices, [[0, 1, 2]], Host(), ['a', 'b'], ['0', '1'],
                              config, 'per_clip', 'fixture', tmp_path)
    saved = []
    def checkpoint(path):
        assert path.parent.is_dir()
        saved.append(path)
    trainer = SimpleNamespace(global_step=25, save_checkpoint=checkpoint)
    probe = module.TrainingProbe(dataset(), tmp_path / 'curves')
    model.window = [1.]
    probe.on_train_batch_end(trainer, model, None, None, 0)
    assert not saved
    model.window = []
    def fail(*args, **kwargs):
        model.host.checkpoint_layers[0].training = False
        raise RuntimeError('measurement failure')
    monkeypatch.setattr(module, 'measure', fail)
    with pytest.raises(RuntimeError, match='measurement failure'):
        probe.on_train_batch_end(trainer, model, None, None, 0)
    assert len(saved) == 1
    assert model.appearance.training
    assert [layer.training for layer in model.host.checkpoint_layers] == [True, False]


def test_manual_pause_blocks_legacy_automatic_resume(tmp_path, monkeypatch):
    measurements(monkeypatch)
    module = importlib.import_module('mesh_accuracy_priority_queue')
    (tmp_path / 'skeletonllm_manual_pause.json').write_text('{"resume_required_user_action": true}')
    def forbidden(*args, **kwargs):
        raise AssertionError('No subprocess should be started during manual hold')
    monkeypatch.setattr(module.subprocess, 'run', forbidden)
    monkeypatch.setattr(module.subprocess, 'Popen', forbidden)
    state = {}
    module.resume_training(tmp_path, state, {})
    assert state['resume_state'] == 'suppressed_by_manual_pause'
