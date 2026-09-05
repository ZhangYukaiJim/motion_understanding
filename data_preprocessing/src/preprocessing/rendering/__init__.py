"""Depth rendering helpers for preprocessing."""

from .draction_adapter import DrActionRenderConfig, SkeletonLLMDrActionAdapter
from .mesh_depth_renderer import DepthRenderConfig, MeshDepthRenderer
from .mesh_rgb_renderer import MeshRgbRenderConfig, MeshRgbRenderer, composite_mesh_rgba
from .mhr_topology import extract_mhr_faces, load_mhr_model

__all__ = [
    "DepthRenderConfig",
    "DrActionRenderConfig",
    "MeshDepthRenderer",
    "MeshRgbRenderConfig",
    "MeshRgbRenderer",
    "SkeletonLLMDrActionAdapter",
    "composite_mesh_rgba",
    "extract_mhr_faces",
    "load_mhr_model",
]
