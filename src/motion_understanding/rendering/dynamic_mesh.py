"""Versioned renderer for colors that vary by sampled frame."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def render_temporal_colors(colors: torch.Tensor, cache: dict[str, torch.Tensor]) -> torch.Tensor:
    """Render ``[T,V,3]`` colors through the existing per-frame raster cache.

    The v1 cache intentionally stores local vertex IDs, not person IDs. This
    path therefore supports colors shared by every person in a sampled frame;
    callers must not use it for person-specific appearance without a new cache
    contract that preserves instance IDs.
    """
    if colors.ndim != 3 or colors.shape[-1] != 3 or not torch.isfinite(colors).all():
        raise ValueError('Expected finite temporal colors [T,V,3]')
    if 'pixel_indices' not in cache:
        raise ValueError('Temporal colors require a flattened versioned raster cache')
    ids = cache['vertex_ids'].long()
    weights = cache['weights'].to(colors.dtype)
    shade = cache['shade'].to(colors.dtype)
    if ids.shape[-1] != 3 or ids.shape != weights.shape:
        raise ValueError('Invalid raster interpolation shape')
    shape = tuple(int(v) for v in cache['shape'])
    if len(shape) != 3 or shape[0] != len(colors):
        raise ValueError(f'Frame count mismatch: cache={shape}, colors={tuple(colors.shape)}')
    height, width = shape[1:]
    pixels = cache['pixel_indices'].long()
    frame_size = height * width
    frame_ids = torch.div(pixels, frame_size, rounding_mode='floor')
    if frame_ids.numel() and (frame_ids.min() < 0 or frame_ids.max() >= len(colors)):
        raise ValueError('Raster pixel index is outside the temporal color range')
    rgb = (colors[frame_ids[:, None], ids] * weights[..., None]).sum(-2)
    rgb = rgb * shade[..., None]
    image = colors.new_zeros((len(colors) * frame_size, 3)).index_copy(0, pixels, rgb)
    image = image.reshape(len(colors), height, width, 3).permute(0, 3, 1, 2)
    factor = int(cache['supersample'])
    if factor > 1:
        image = F.avg_pool2d(image, factor)
    return image.clamp(0, 1)


def temporal_static_colors(colors: torch.Tensor, frames: int) -> torch.Tensor:
    """Expand a static ``[V,3]`` table using the explicit temporal contract."""
    if colors.ndim != 2 or colors.shape[-1] != 3 or frames < 1:
        raise ValueError('Expected static colors [V,3] and positive frame count')
    return colors.unsqueeze(0).expand(frames, -1, -1)


def render_instance_colors(colors: torch.Tensor, cache: dict[str, torch.Tensor]) -> torch.Tensor:
    """Render [T,M,V,3] through v2 caches with explicit per-frame instance IDs."""
    if int(cache.get('version', -1)) != 2 or 'instance_ids' not in cache:
        raise ValueError('Instance colors require a version 2 instance-aware raster cache')
    if colors.ndim != 4 or colors.shape[-1] != 3 or not torch.isfinite(colors).all():
        raise ValueError('Expected finite instance colors [T,M,V,3]')
    frames, people, vertices, _ = colors.shape
    shape = tuple(int(v) for v in cache['shape'])
    if len(shape) != 3 or shape[0] != frames or min(shape) < 1 or min(people, vertices) < 1:
        raise ValueError('Invalid color/cache dimensions')
    ids = cache['vertex_ids'].long()
    instances = cache['instance_ids'].long()
    pixels = cache['pixel_indices'].long()
    if ids.shape != (len(pixels), 3) or instances.shape != pixels.shape:
        raise ValueError('Instance cache arrays disagree')
    if ids.numel() and (ids.min() < 0 or ids.max() >= vertices or instances.min() < 0 or instances.max() >= people):
        raise ValueError('Instance or vertex ID is outside the color table')
    # Use the tested temporal interpolation path with a frame-local packed table.
    packed = {**cache, 'vertex_ids': ids + instances[:, None] * vertices}
    return render_temporal_colors(colors.reshape(frames, people * vertices, 3), packed)
