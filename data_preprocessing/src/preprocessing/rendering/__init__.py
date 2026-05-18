"""Depth rendering helpers for preprocessing."""

from .mesh_depth_renderer import DepthRenderConfig, MeshDepthRenderer
from .mhr_topology import extract_mhr_faces, load_mhr_model

__all__ = [
    "DepthRenderConfig",
    "MeshDepthRenderer",
    "extract_mhr_faces",
    "load_mhr_model",
]
