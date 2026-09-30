from types import SimpleNamespace
import importlib
from pathlib import Path

import pytest
import torch

from motion_understanding.data.mesh_rgb_teacher import raster_foreground
from motion_understanding.lightning.mesh_distillation_module import MeshDistillationModule


class FeatureHost:
    def features(self, images, mask):
        target = images.mean((2, 3))
        return target, mask.sum((1, 2, 3)) > 0, torch.tensor([[1, 2, 2]])

    def assert_frozen(self):
        pass


def model_and_batch(tmp_path, mode):
    host = SimpleNamespace(assert_frozen=lambda: None, loss=lambda images, label, labels: images.square().mean())
    feature = FeatureHost()
    config = {'objective': mode, 'appearance': {'gray': [.6, .6, .6], 'hidden_dim': 4},
              'training': {'learning_rate': .001, 'feature_weight': .1,
                           'gray_weight': .0001, 'smoothness_weight': .001}}
    module = MeshDistillationModule([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]],
        host, feature, ['a', 'b'], ['fixture'], config, 'contract', tmp_path)
    cache = {'shape': torch.tensor([1, 2, 2]), 'pixel_indices': torch.tensor([0, 1, 2]),
             'vertex_ids': torch.tensor([[0, 1, 2]]*3), 'weights': torch.ones(3, 3)/3,
             'shade': torch.ones(3), 'supersample': torch.tensor(1)}
    batch = {'record': {'id': 'fixture', 'action': 'a'}, 'cache': cache,
        'teacher': {'embedding': torch.tensor([[.8, .2, .1]]),
                    'grid': torch.tensor([[1, 2, 2]]), 'valid': torch.tensor([True])}}
    return module, batch


@pytest.mark.parametrize('mode', ['nll', 'feature', 'combined'])
def test_objective_backward_and_component_means(tmp_path, mode):
    module, batch = model_and_batch(tmp_path, mode)
    module.log_dict = lambda *args, **kwargs: None
    loss = module.training_step(batch, 0)
    loss.backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in module.appearance.parameters())
    module.on_before_optimizer_step(None)
    assert not module.window and not module.components
    assert module.last_metrics['contributing_microbatches'] == 1
    assert (module.last_metrics['nll'] == 0) == (mode == 'feature')
    assert (module.last_metrics['feature'] == 0) == (mode == 'nll')
    assert all(key.startswith('appearance.') for key in module.state_dict())


def test_mismatched_teacher_visibility_is_rejected(tmp_path):
    module, batch = model_and_batch(tmp_path, 'feature')
    assert raster_foreground(batch['cache']).sum() > 0
    batch['teacher']['valid'][0] = False
    with pytest.raises(ValueError, match='visibility'):
        module.training_step(batch, 0)


def test_balanced_training_traversal_is_reproducible(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    order = importlib.import_module('train_mesh_distillation').balanced_order
    manifest = {'action_labels': ['a', 'b', 'c'], 'clips': [
        {'id': f'{label}{i}', 'action': label} for label in ('a', 'b', 'c') for i in range(4)]}
    left = order(manifest, 0)
    assert left == order(manifest, 0)
    assert left != order(manifest, 1)
    assert sorted(row['id'] for row in left['clips']) == sorted(row['id'] for row in manifest['clips'])
    for i in range(0, len(left['clips']), 3):
        assert {row['action'] for row in left['clips'][i:i+3]} == {'a', 'b', 'c'}
    with pytest.raises(ValueError, match='equal per-class'):
        order({**manifest, 'clips': manifest['clips'][:-1]}, 0)
