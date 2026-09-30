from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.models.frozen_qwen_action import action_prompt, selected_answer_loss
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import immutable_json, load_config


def triangle():
    return np.array([[-.3, -.3, 2], [.3, -.3, 2], [0, .3, 2]], np.float32), np.array([[0, 1, 2]], np.int32)


def cache():
    return {'vertex_ids': torch.tensor([[0, 1, 2], [0, 1, 2]]),
            'weights': torch.tensor([[.2, .3, .5], [.4, .4, .2]]),
            'shade': torch.tensor([.8, .9]), 'pixel_indices': torch.tensor([0, 5]),
            'shape': torch.tensor([2, 2, 2]), 'supersample': torch.tensor(1)}


def test_appearance_is_gray_initially_and_receives_gradients():
    vertices, faces = triangle()
    model = StaticMeshAppearance(vertices, faces)
    torch.testing.assert_close(model(), model.gray.expand(3, 3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    for _ in range(2):
        optimizer.zero_grad()
        images = render_colors(model(), cache())
        images.square().mean().backward()
        assert model.network[-1].weight.grad.norm() > 0
        optimizer.step()
    assert model.network[0].weight.grad.norm() > 0
    assert not torch.equal(model(), model.gray.expand(3, 3))


def test_sparse_color_gradient_matches_finite_difference():
    colors = torch.tensor([[.2, .3, .4], [.4, .5, .6], [.3, .4, .5]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: render_colors(x, cache()), (colors,), atol=1e-6)
    image = render_colors(colors, cache())
    assert image.shape == (2, 3, 2, 2)
    assert image[0, :, 1, 1].sum() == 0


def test_empty_render_and_supersampling():
    arrays = cache()
    for key in ('vertex_ids', 'weights', 'shade', 'pixel_indices'):
        arrays[key] = arrays[key][:0]
    arrays['supersample'] = torch.tensor(2)
    images = render_colors(torch.ones(3, 3, requires_grad=True), arrays)
    assert images.shape == (2, 3, 1, 1)
    assert images.sum() == 0


def test_selected_token_loss_and_gradients_match_masked_full_loss():
    torch.manual_seed(0)
    logits = torch.randn(1, 10, 17, requires_grad=True)
    labels = torch.tensor([[3, 4, 8]])
    positions = torch.tensor([6, 7, 8])
    selected = selected_answer_loss(logits[:, positions], labels)
    target = torch.full((1, 10), -100)
    target[:, positions] = labels
    full = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    torch.testing.assert_close(selected, full)
    torch.testing.assert_close(torch.autograd.grad(selected, logits, retain_graph=True)[0], torch.autograd.grad(full, logits)[0])


def test_prompt_uses_only_supplied_labels():
    prompt = action_prompt(['eat food', 'drink water'])
    assert 'eat food' in prompt
    assert 'clapping' not in prompt
    assert 'gray' not in prompt


def test_contract_does_not_allow_overwrite(tmp_path):
    path = tmp_path / 'contract.json'
    immutable_json(path, {'a': 1})
    immutable_json(path, {'a': 1})
    with pytest.raises(ValueError, match='Immutable'):
        immutable_json(path, {'a': 2})


def prepare_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('prepare_mesh', root / 'data_preprocessing/scripts/prepare_ntu_mesh_training.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frame_sampling_matches_historical_example():
    sample = prepare_module().sample_indices
    assert sample(116, 12, 0) == [4, 16, 22, 29, 46, 57, 65, 67, 84, 90, 105, 112]
    assert sample(12, 12) == list(range(12))
    assert len(sample(3, 12)) == 12
    with pytest.raises(ValueError):
        sample(0)


def test_balanced_selection_has_no_duplicates():
    choose = prepare_module().select_balanced
    rows = [{'id': f'{action}-{i}', 'action_id': action, 'camera': i % 3, 'setup': i % 2, 'subject': i % 4}
            for action in range(1, 49) for i in range(10)]
    result = choose(rows, 5, 0)
    assert len(result) == len({r['id'] for r in result}) == 240
    assert result == choose(rows, 5, 0)
    with pytest.raises(ValueError, match='Not enough'):
        choose(rows, 11, 0)


@pytest.mark.skipif(os.environ.get('MESH_GPU_TEST') != '1', reason='Explicit GPU 0 renderer test only')
def test_gpu_raster_projection_and_joint_occlusion():
    from motion_understanding.rendering.fixed_mesh import FixedMeshRasterizer
    vertices, faces = triangle()
    cfg = {'height': 32, 'width': 64, 'supersample': 1, 'ambient': .35, 'diffuse': .65, 'znear': .05, 'zfar': 50}
    render = FixedMeshRasterizer(faces, cfg)
    k = np.array([[60, 0, 32], [0, 60, 16], [0, 0, 1]], np.float32)
    frame = render.frame(vertices[None], k, (64, 32))
    assert frame['valid'].sum() > 50
    yy, xx = np.where(frame['valid'])
    assert 28 < xx.mean() < 36 and 11 < yy.mean() < 18
    overlap = render.frame(np.stack([vertices, vertices * 1.5]), k, (64, 32))
    np.testing.assert_array_equal(frame['valid'], overlap['valid'])
