"""One static color field shared by every instance of the MHR topology."""
from __future__ import annotations

import torch
from torch import nn


class StaticMeshAppearance(nn.Module):
    def __init__(self, vertices, faces, hidden_dim=64, gray=(0.62, 0.65, 0.68)):
        super().__init__()
        vertices = torch.as_tensor(vertices, dtype=torch.float32)
        faces = torch.as_tensor(faces, dtype=torch.long)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not torch.isfinite(vertices).all():
            raise ValueError('Expected finite template vertices [V,3]')
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError('Invalid template faces')
        center = (vertices.max(0).values + vertices.min(0).values) / 2
        scale = (vertices.max(0).values - vertices.min(0).values).max()
        if scale <= 0:
            raise ValueError('Degenerate template')
        self.register_buffer('coordinates', (vertices - center) / scale)
        self.register_buffer('gray', torch.tensor(gray, dtype=torch.float32))
        if self.gray.shape != (3,) or not ((self.gray > 0) & (self.gray < 1)).all():
            raise ValueError('Gray must contain three values strictly between zero and one')
        edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        self.register_buffer('edges', torch.unique(edges.sort(1).values, dim=0))
        self.network = nn.Sequential(nn.Linear(3, hidden_dim), nn.SiLU(),
                                     nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))
        nn.init.zeros_(self.network[-1].weight)
        with torch.no_grad():
            self.network[-1].bias.copy_(torch.logit(self.gray))

    def forward(self):
        return self.network(self.coordinates).sigmoid()

    def regularization(self, colors):
        smooth = (colors[self.edges[:, 0]] - colors[self.edges[:, 1]]).square().mean()
        gray = (colors - self.gray).square().mean()
        return smooth, gray
