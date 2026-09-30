import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from motion_understanding.models.diagnostic_mesh_colors import PerClipSurfaceColors
from motion_understanding.models.qwen_candidate_action import (CANDIDATE_FORMAT, QwenCandidateAction,
                                                               candidate_answer_text, evaluation_checkpoint_state)
from motion_understanding.rendering.fixed_mesh import render_colors


def script(name, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module(name)


def test_fixed_probe_is_balanced_deterministic_and_train_only(monkeypatch):
    module = script('prepare_mesh_accuracy', monkeypatch)
    manifest = {'clips': [{'id': f'{label}{i}', 'action': label} for label in ('a', 'b') for i in range(8)]}
    result = module.balanced_probe(manifest, ['a', 'b'], 2)
    assert result == module.balanced_probe(manifest, ['a', 'b'], 2)
    assert len(result['clips']) == 4
    assert [row['action'] for row in result['clips']] == ['a', 'a', 'b', 'b']
    assert result['diagnostic_training_only']
    with pytest.raises(ValueError):
        module.balanced_probe(manifest, ['not_training'], 2)


def test_candidate_mean_sum_eos_and_causal_positions():
    host = QwenCandidateAction.__new__(QwenCandidateAction)
    host.device = torch.device('cpu')
    host.processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda label, add_special_tokens: [2, 3], eos_token_id=4))
    seen = {}
    logits = torch.arange(15, dtype=torch.float32).reshape(1, 3, 5) / 8
    def forward(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(logits=logits)
    host.model = forward
    prefix = {'input_ids': torch.tensor([[0, 1]]), 'attention_mask': torch.ones(1, 2, dtype=torch.long),
              'mm_token_type_ids': torch.zeros(1, 2, dtype=torch.long)}
    mean, total, values, answer = host.answer_score(prefix, 'a')
    assert answer == [2, 3, 4]
    assert seen['logits_to_keep'].tolist() == [1, 2, 3]
    assert seen['input_ids'].tolist() == [[0, 1, 2, 3, 4]]
    torch.testing.assert_close(mean, -F.cross_entropy(logits.flatten(0, 1), torch.tensor(answer)))
    torch.testing.assert_close(total, mean * 3)
    assert prefix['input_ids'].shape == (1, 2)


def test_candidate_scoring_uses_benchmark_json_answer_format():
    assert candidate_answer_text('drink water') == (
        '{"label":"drink water","evidence":"The body motion supports this action."}'
    )
    host = QwenCandidateAction.__new__(QwenCandidateAction)
    host.checkpoint_layers = []
    host.inputs = lambda images, prompt: {'input_ids': torch.tensor([[0]]),
                                          'attention_mask': torch.ones(1, 1, dtype=torch.long),
                                          'mm_token_type_ids': torch.zeros(1, 1, dtype=torch.long)}
    seen = []
    def answer_score(prefix, label, answer_text=None):
        seen.append((label, answer_text))
        return torch.tensor(-1.), torch.tensor(-2.), torch.tensor([[-1.]]), [1]
    host.answer_score = answer_score
    result = host.score_candidates(torch.zeros(1), 'json prompt', ['a', 'b'])
    assert result['answer_encoding'] == f'{CANDIDATE_FORMAT}_then_eos'
    assert seen == [(label, candidate_answer_text(label)) for label in ('a', 'b')]
    assert result['scores'][0]['answer_text'] == candidate_answer_text('a')


def test_candidate_evaluation_restores_checkpoint_flags_after_error():
    layers = [SimpleNamespace(training=True), SimpleNamespace(training=False)]
    with pytest.raises(RuntimeError):
        with evaluation_checkpoint_state(layers):
            assert not any(x.training for x in layers)
            raise RuntimeError('fixture')
    assert [x.training for x in layers] == [True, False]


def test_oracle_initializes_gray_and_updates_only_selected_clip():
    vertices = np.array([[0, 0, 0], [1, 1, 1], [0, 1, 0]], np.float32)
    model = PerClipSurfaceColors(vertices, 2, [.62, .65, .68], bins=2)
    torch.testing.assert_close(model(0), torch.tensor([.62, .65, .68]).expand(3, 3))
    model(1).sum().backward()
    assert model.logits.grad[0].count_nonzero() == 0
    assert model.logits.grad[1].count_nonzero() > 0
    with pytest.raises(ValueError, match='cannot generalize'):
        model(2)


def test_surface_renderer_directional_derivative_fp32():
    colors = torch.full((3, 3), .5, requires_grad=True)
    cache = {'vertex_ids': torch.tensor([[0, 1, 2]]), 'weights': torch.tensor([[.2, .3, .5]]),
             'shade': torch.tensor([.8]), 'pixel_indices': torch.tensor([0]),
             'shape': torch.tensor([1, 2, 2]), 'supersample': torch.tensor(1)}
    def objective(c):
        return (render_colors(c, cache) - .1).square().mean()
    grad, = torch.autograd.grad(objective(colors), colors)
    direction = torch.arange(9).reshape(3, 3).float() / 10
    epsilon = .001
    fd = (objective(colors + epsilon * direction) - objective(colors - epsilon * direction)) / (2 * epsilon)
    torch.testing.assert_close(fd, (grad * direction).sum(), atol=1e-5, rtol=1e-3)


def test_paired_flips_are_matched_by_identity(monkeypatch):
    module = script('run_mesh_accuracy', monkeypatch)
    gray = [{'sequence_id': 'a', 'subject': 1, 'action': 'x', 'parsed_label': 'x'},
            {'sequence_id': 'b', 'subject': 2, 'action': 'y', 'parsed_label': 'x'}]
    changed = [{**gray[1], 'parsed_label': 'y'}, {**gray[0], 'parsed_label': 'z'}]
    result = module.paired_changes(gray, changed, 'parsed_label')
    assert result['changed_predictions'] == 2
    assert result['correct_to_incorrect'] == result['incorrect_to_correct'] == 1
    assert result['delta'] == 0


def test_accumulation_logs_mean_of_all_microbatches(tmp_path):
    from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule
    host = SimpleNamespace(assert_frozen=lambda: None)
    cfg = {'appearance': {'gray': [.62, .65, .68]}, 'training': {'grid_bins': 2}}
    module = MeshOverfitModule([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], host,
                              ['a', 'b'], ['one', 'two'], cfg, 'per_clip', 'test', tmp_path)
    module.window = [1., 2., 3., 6.]
    module.appearance(0).sum().backward()
    module.log_dict = lambda *args, **kwargs: None
    module.on_before_optimizer_step(None)
    assert module.last_metrics['action_loss_microbatch_mean'] == 3
    assert module.last_metrics['contributing_microbatches'] == 4
    assert module.window == []


def test_per_vertex_control_has_independent_clip_vertex_colors(tmp_path):
    from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule
    host = SimpleNamespace(assert_frozen=lambda: None)
    cfg = {'appearance': {'gray': [.62, .65, .68]}, 'training': {'grid_bins': 2}}
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    module = MeshOverfitModule(vertices, [[0, 1, 2]], host, ['a', 'b'], ['one', 'two'], cfg,
                               'per_vertex', 'test', tmp_path)
    assert module.appearance.logits.shape == (2, 3, 3)
    baseline = module.colors('two').detach().clone()
    with torch.no_grad():
        module.appearance.logits[0, 1, 0].add_(1)
    assert module.colors('one')[1, 0] != baseline[1, 0]
    torch.testing.assert_close(module.colors('two'), baseline)


def test_balanced_overfit_resume_matches_uninterrupted(tmp_path):
    import lightning as L
    from torchdata.stateful_dataloader import StatefulDataLoader
    from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule, OptimizerBoundaryCheckpoint
    from motion_understanding.data.datasets.ntu_mesh_sequence import single_clip_collate
    class Host:
        def loss(self, images, label, labels):
            return (images - (.2 if label == 'a' else .7)).square().mean()
        def assert_frozen(self):
            pass
    class Dataset(torch.utils.data.Dataset):
        def __len__(self):
            return 8
        def __getitem__(self, i):
            return {'record': {'id': str(i), 'action': 'a' if i % 2 else 'b'}, 'cache': {
                'vertex_ids': torch.tensor([[0, 1, 2]]), 'weights': torch.tensor([[.2, .3, .5]]),
                'shade': torch.tensor([.8]), 'pixel_indices': torch.tensor([0]),
                'shape': torch.tensor([1, 2, 2]), 'supersample': torch.tensor(1)}}
    def fit(root, steps, checkpoint=None):
        L.seed_everything(7)
        cfg = {'appearance': {'gray': [.62, .65, .68]}, 'training': {'grid_bins': 2, 'learning_rate': .01}}
        module = MeshOverfitModule([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], Host(),
                                  ['a', 'b'], [str(i) for i in range(8)], cfg, 'per_clip', 'fixture', root)
        loader = StatefulDataLoader(Dataset(), batch_size=1, shuffle=False, num_workers=0,
                                    collate_fn=single_clip_collate)
        callback = OptimizerBoundaryCheckpoint(dirpath=root / 'ckpt', every_n_train_steps=1, save_last=True)
        trainer = L.Trainer(accelerator='cpu', devices=1, max_steps=steps, max_epochs=-1, logger=False,
                            callbacks=[callback], accumulate_grad_batches=4, enable_progress_bar=False, enable_model_summary=False)
        trainer.fit(module, loader, ckpt_path=checkpoint)
        return module.state_dict(), callback.last_model_path
    complete, _ = fit(tmp_path / 'full', 5)
    _, checkpoint = fit(tmp_path / 'part', 2)
    resumed, _ = fit(tmp_path / 'part', 5, checkpoint)
    for key in complete:
        torch.testing.assert_close(complete[key], resumed[key], atol=1e-7, rtol=1e-6)
