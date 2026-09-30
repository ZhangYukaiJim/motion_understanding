"""Aligned, silhouette-masked RGB supervision; never an inference-time input."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def raster_foreground(cache):
    """Fractional silhouette coverage from immutable supersampled visibility."""
    shape = tuple(int(value) for value in cache['shape'])
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError('Expected positive [T,H,W] raster shape')
    factor = int(cache['supersample'])
    if factor < 1 or shape[1] % factor or shape[2] % factor:
        raise ValueError('Raster shape must be divisible by supersample factor')
    indices = cache['pixel_indices'].long()
    if indices.ndim != 1 or (indices < 0).any() or (indices >= np.prod(shape)).any():
        raise ValueError('Invalid foreground pixel indices')
    if len(indices) > 1 and (indices[1:] <= indices[:-1]).any():
        raise ValueError('Foreground pixel indices must be unique and ordered')
    mask = torch.zeros(int(np.prod(shape)), dtype=torch.float32, device=indices.device)
    mask.index_fill_(0, indices, 1)
    return F.avg_pool2d(mask.reshape(shape)[:, None], factor)


def read_aligned_rgb(clip, output_size):
    """Sequential video decoding uses the original zero-based source indices."""
    import cv2

    path = Path(clip['rgb_path'])
    if not path.is_file():
        raise FileNotFoundError(path)
    frames = clip['frames']
    indices = [frame['source_frame_index'] for frame in frames]
    if not indices or any(type(index) is not int or index < 0 for index in indices):
        raise ValueError('Source frame indices must be nonnegative integers')
    if indices != sorted(indices):
        raise ValueError('Source frames must be chronological; duplicates are allowed')
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0 or max(indices) >= count:
            raise ValueError('Invalid video metadata or out-of-bounds source frame')
        for frame in frames:
            if (tuple(frame['image_size']) != size
                    or not np.isclose(frame['timestamp'], frame['source_frame_index']/fps, atol=1e-6, rtol=0)):
                raise ValueError('RGB size/time does not match the original mesh fit')
        wanted, decoded = set(indices), {}
        for index in range(max(indices)+1):
            if not capture.grab():
                raise ValueError(f'Failed to decode RGB frame {index}')
            if index in wanted:
                ok, bgr = capture.retrieve()
                if not ok or bgr is None:
                    raise ValueError(f'Failed to retrieve RGB frame {index}')
                rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()/255
                decoded[index] = F.interpolate(rgb[None], size=output_size, mode='bicubic',
                                               align_corners=False, antialias=True)[0].clamp(0, 1)
        return torch.stack([decoded[index] for index in indices])
    finally:
        capture.release()


def foreground_weights(mask, grid_thw, merge_size):
    """One row-major weight vector per post-merge image grid, not patch matching."""
    if mask.ndim != 4 or mask.shape[1] != 1 or not torch.isfinite(mask).all():
        raise ValueError('Expected finite [T,1,H,W] foreground coverage')
    if (mask < 0).any() or (mask > 1).any() or merge_size < 1:
        raise ValueError('Invalid coverage range or merge size')
    if grid_thw.shape != (len(mask), 3):
        raise ValueError('Exactly one image grid per sampled frame is required')
    weights = []
    for coverage, (time, height, width) in zip(mask, grid_thw.tolist()):
        if time != 1 or min(height, width) < 1 or height % merge_size or width % merge_size:
            raise ValueError('Expected independent-image grids divisible by spatial merge size')
        value = F.adaptive_avg_pool2d(coverage, (height//merge_size, width//merge_size))
        weights.append(value.flatten())
    return weights


def pool_foreground(tokens, weights):
    if tokens.ndim != 2 or not torch.isfinite(tokens).all():
        raise ValueError('Expected finite visual token matrix')
    if len(tokens) != sum(len(weight) for weight in weights):
        raise ValueError('Visual token count does not match foreground grids')
    pooled, valid = [], []
    for block, weight in zip(tokens.split([len(weight) for weight in weights]), weights):
        weight = weight.to(device=tokens.device, dtype=torch.float32)
        if not torch.isfinite(weight).all() or (weight < 0).any():
            raise ValueError('Invalid token weights')
        denominator = weight.sum()
        pooled.append((block.float()*weight[:, None]).sum(0)/denominator.clamp_min(1e-8))
        valid.append(denominator > 0)
    return torch.stack(pooled), torch.stack(valid)


def foreground_feature_loss(prediction, target, valid):
    if prediction.ndim != 2 or target.shape != prediction.shape or valid.shape != prediction.shape[:1]:
        raise ValueError('Aligned per-frame pooled embeddings are required')
    if valid.dtype != torch.bool or not valid.any():
        raise ValueError('At least one visible-person frame is required for feature supervision')
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError('Nonfinite pooled embedding')
    if target.requires_grad:
        raise ValueError('Offline RGB targets must be detached')
    return (1-F.cosine_similarity(prediction[valid].float(), target[valid].float(), dim=-1)).mean()
