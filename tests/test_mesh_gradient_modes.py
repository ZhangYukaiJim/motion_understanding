from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_gradient_audit_matches_modes_and_restores_flags(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'scripts'))
    from audit_mesh_gradient_modes import audit, layer_mode
    class Host:
        checkpoint_layers = [SimpleNamespace(training=True), SimpleNamespace(training=False)]
        def loss(self, images, label, labels):
            assert self.checkpoint_layers[0].training == self.checkpoint_layers[1].training
            return (images - .2).square().mean()
        def assert_frozen(self):
            pass
    host = Host()
    cache = {'vertex_ids': torch.tensor([[0, 1, 2]]), 'weights': torch.tensor([[.2, .3, .5]]),
             'shade': torch.tensor([.8]), 'pixel_indices': torch.tensor([0]),
             'shape': torch.tensor([1, 2, 2]), 'supersample': torch.tensor(1)}
    result = audit(host, torch.full((3, 3), .5), cache, 'a', ['a', 'b'], float('inf'))
    assert len(result['directions']) == 16
    for record in result['directions']:
        assert record['finite_difference'] == pytest.approx(record['autograd_derivative'], rel=.001, abs=1e-5)
    assert [layer.training for layer in host.checkpoint_layers] == [True, False]
    with pytest.raises(RuntimeError):
        with layer_mode(host.checkpoint_layers, False):
            raise RuntimeError('test')
    assert [layer.training for layer in host.checkpoint_layers] == [True, False]


def test_processor_segment_audit_detects_incorrect_backward(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from audit_mesh_processor_gradients import audit_segment

    colors = torch.full((3, 3), .5)
    assert audit_segment(lambda value: value * .7, colors)['passed']

    class WrongGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.clone()

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output * 3

    assert not audit_segment(WrongGradient.apply, colors)['passed']


def test_handoff_refuses_unrelated_or_finished_processes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from finish_mesh_gradient_audit import validate_processes

    supervisor = {'state': 'S', 'args': ['python', 'mesh_accuracy_priority_queue.py']}
    worker = {'state': 'R', 'args': ['python', 'run_mesh_accuracy.py', '--stage', 'phase0']}
    validate_processes(supervisor, worker)
    with pytest.raises(RuntimeError):
        validate_processes({**supervisor, 'args': ['python', 'other_user_job.py']}, worker)
    with pytest.raises(RuntimeError):
        validate_processes(supervisor, {**worker, 'state': 'Z'})
