"""Identity-conditioned tables for training-only capacity tests, never deployment."""
import torch
from torch import nn


class PerClipSurfaceColors(nn.Module):
    def __init__(self, vertices, clips, gray, bins=4):
        super().__init__()
        if clips < 1 or bins < 1:
            raise ValueError('Positive clip and grid sizes required')
        xyz = torch.as_tensor(vertices, dtype=torch.float32)
        span = (xyz.max(0).values - xyz.min(0).values).clamp_min(1e-6)
        cells = ((xyz - xyz.min(0).values) / span * bins).long().clamp(0, bins - 1)
        flat = cells[:, 0] * bins * bins + cells[:, 1] * bins + cells[:, 2]
        occupied, inverse = torch.unique(flat, sorted=True, return_inverse=True)
        neutral = torch.as_tensor(gray, dtype=torch.float32)
        if neutral.shape != (3,) or not ((neutral > 0) & (neutral < 1)).all():
            raise ValueError('Gray must be three RGB values strictly inside (0,1)')
        self.register_buffer('vertex_cells', inverse)
        self.logits = nn.Parameter(torch.logit(neutral).expand(clips, len(occupied), 3).clone())

    def forward(self, clip_index):
        if not 0 <= clip_index < len(self.logits):
            raise ValueError('Unknown training clip; oracle cannot generalize')
        return self.logits[clip_index].sigmoid()[self.vertex_cells]


class PerClipVertexColors(nn.Module):
    """Independent RGB logits for every canonical vertex in every training clip."""

    def __init__(self, vertices, clips, gray):
        super().__init__()
        vertex_count = len(vertices)
        if clips < 1 or vertex_count < 1:
            raise ValueError('Positive clip and vertex counts required')
        neutral = torch.as_tensor(gray, dtype=torch.float32)
        if neutral.shape != (3,) or not ((neutral > 0) & (neutral < 1)).all():
            raise ValueError('Gray must be three RGB values strictly inside (0,1)')
        self.vertex_count = vertex_count
        self.logits = nn.Parameter(torch.logit(neutral).expand(clips, vertex_count, 3).clone())

    def forward(self, clip_index):
        if not 0 <= clip_index < len(self.logits):
            raise ValueError('Unknown training clip; oracle cannot generalize')
        return self.logits[clip_index].sigmoid()
