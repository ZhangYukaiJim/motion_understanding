import numpy as np
import pytest
import torch

from motion_understanding.data.mesh_rgb_teacher import (
    foreground_feature_loss, foreground_weights, pool_foreground, raster_foreground, read_aligned_rgb,
)


def test_mask_matches_supersampled_coverage_and_empty_frame():
    cache = {'shape': torch.tensor([2, 4, 4]), 'supersample': torch.tensor(2),
             'pixel_indices': torch.tensor([0, 1, 4, 5, 10])}
    mask = raster_foreground(cache)
    assert mask.shape == (2, 1, 2, 2)
    assert torch.equal(mask[0, 0], torch.tensor([[1., 0.], [0., .25]]))
    assert not mask[1].any()
    cache['pixel_indices'] = torch.tensor([0, 0])
    with pytest.raises(ValueError, match='unique'):
        raster_foreground(cache)


def test_post_merge_pooling_keeps_grid_order_and_gradients():
    mask = torch.tensor([[[[1., 0.], [0., .5]]], [[[0., 0.], [0., 0.]]]])
    weights = foreground_weights(mask, torch.tensor([[1, 4, 4], [1, 4, 4]]), 2)
    tokens = torch.arange(16.).reshape(8, 2).requires_grad_()
    pooled, valid = pool_foreground(tokens, weights)
    assert torch.allclose(pooled[0], (tokens[0]+.5*tokens[3])/1.5)
    assert valid.tolist() == [True, False]
    assert torch.equal(pooled[1], torch.zeros(2))
    pooled.sum().backward()
    assert tokens.grad[0].abs().sum() > 0
    assert tokens.grad[3].abs().sum() > 0
    assert tokens.grad[[1, 2, 4, 5, 6, 7]].abs().sum() == 0


def test_feature_loss_excludes_missing_frames_and_detaches_teacher():
    prediction = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    target = torch.tensor([[1., 1.], [1., 0.]])
    valid = torch.tensor([True, False])
    loss = foreground_feature_loss(prediction, target, valid)
    assert loss.item() == pytest.approx(1-2**-.5)
    loss.backward()
    assert prediction.grad[0].abs().sum() > 0
    assert prediction.grad[1].abs().sum() == 0
    with pytest.raises(ValueError, match='detached'):
        foreground_feature_loss(prediction, target.requires_grad_(), valid)
    with pytest.raises(ValueError, match='visible'):
        foreground_feature_loss(prediction, target.detach(), torch.zeros(2, dtype=torch.bool))


def test_rgb_decoding_preserves_duplicate_indices_and_checks_time(tmp_path):
    cv2 = pytest.importorskip('cv2')
    path = tmp_path/'fixture.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (32, 24))
    if not writer.isOpened():
        pytest.skip('OpenCV MJPG encoder unavailable')
    for value in (20, 80, 140, 200):
        writer.write(np.full((24, 32, 3), value, np.uint8))
    writer.release()
    clip = {'rgb_path': str(path), 'frames': [{'source_frame_index': i, 'timestamp': i/10,
            'image_size': [32, 24]} for i in (1, 1, 3)]}
    images = read_aligned_rgb(clip, (12, 16))
    assert images.shape == (3, 3, 12, 16)
    assert torch.equal(images[0], images[1])
    assert images[0].mean().item() == pytest.approx(80/255, abs=.01)
    assert images[2].mean().item() == pytest.approx(200/255, abs=.01)
    clip['frames'][0]['timestamp'] = .2
    with pytest.raises(ValueError, match='size/time'):
        read_aligned_rgb(clip, (12, 16))
