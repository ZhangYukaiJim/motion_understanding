import pytest
import torch

from motion_understanding.rendering.dynamic_mesh import render_instance_colors, render_temporal_colors, temporal_static_colors
from motion_understanding.rendering.fixed_mesh import render_colors


def cache():
    return {'vertex_ids': torch.tensor([[0, 1, 2], [0, 2, 1]]),
            'weights': torch.tensor([[.2, .3, .5], [.4, .2, .4]]),
            'shade': torch.tensor([.8, .9]), 'pixel_indices': torch.tensor([0, 5]),
            'shape': torch.tensor([2, 2, 2]), 'supersample': torch.tensor(1)}


def test_constant_temporal_colors_match_static_renderer():
    colors = torch.tensor([[.2, .3, .4], [.4, .5, .6], [.6, .7, .8]])
    temporal = temporal_static_colors(colors, 2)
    torch.testing.assert_close(render_temporal_colors(temporal, cache()), render_colors(colors, cache()))


def test_temporal_colors_change_only_their_frame_and_keep_gradients():
    colors = torch.full((2, 3, 3), .5, requires_grad=True)
    colors.data[1, 0] = torch.tensor([1., 0., 0.])
    output = render_temporal_colors(colors, cache())
    assert not torch.equal(output[0], output[1])
    output.square().mean().backward()
    assert colors.grad is not None and colors.grad.abs().sum() > 0


def test_dynamic_renderer_rejects_mismatched_frame_count():
    with pytest.raises(ValueError, match='Frame count mismatch'):
        render_temporal_colors(torch.zeros(1, 3, 3), cache())


def test_instance_renderer_keeps_time_person_and_vertex_gradients_separate():
    data = {**cache(), 'version': torch.tensor(2), 'instance_ids': torch.tensor([1, 0])}
    colors = torch.zeros(2, 2, 3, 3)
    colors[0, 1, :, 0] = 1
    colors[1, 0, :, 1] = 1
    colors.requires_grad_()
    image = render_instance_colors(colors, data)
    torch.testing.assert_close(image[0, :, 0, 0], torch.tensor([.8, 0., 0.]))
    torch.testing.assert_close(image[1, :, 0, 1], torch.tensor([0., .9, 0.]))
    image[0, 0].sum().backward()
    assert colors.grad[0, 1, :, 0].count_nonzero() == 3
    assert colors.grad[1].count_nonzero() == 0
    assert colors.grad[0, 0].count_nonzero() == 0
    assert colors.grad[0, 1, :, 1:].count_nonzero() == 0


def test_empty_instance_cache_renders_black_and_rejects_legacy_ids():
    data = {**cache(), 'version': torch.tensor(2), 'instance_ids': torch.empty(0, dtype=torch.long),
            'vertex_ids': torch.empty(0, 3, dtype=torch.long), 'weights': torch.empty(0, 3),
            'pixel_indices': torch.empty(0, dtype=torch.long), 'shade': torch.empty(0)}
    colors = torch.ones(2, 2, 3, 3)
    assert render_instance_colors(colors, data).count_nonzero() == 0
    with pytest.raises(ValueError, match='version 2'):
        render_instance_colors(colors, cache())
