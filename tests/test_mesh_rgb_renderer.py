from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def test_composite_mesh_rgba_uses_alpha_channel() -> None:
    from preprocessing.rendering.mesh_rgb_renderer import composite_mesh_rgba

    background = np.full((2, 3, 3), 20, dtype=np.uint8)
    mesh = np.zeros((2, 3, 4), dtype=np.uint8)
    mesh[0, 1] = np.array([120, 140, 160, 255], dtype=np.uint8)
    mesh[1, 2] = np.array([220, 120, 20, 128], dtype=np.uint8)

    output = composite_mesh_rgba(mesh, background)

    np.testing.assert_array_equal(output[0, 0], background[0, 0])
    np.testing.assert_array_equal(output[0, 1], mesh[0, 1, :3])
    np.testing.assert_allclose(output[1, 2], np.array([120, 70, 20]), atol=1)


def test_mesh_rgb_renderer_builds_smooth_camera_aligned_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    from preprocessing.rendering.mesh_rgb_renderer import MeshRgbRenderer

    captured: dict[str, object] = {}

    class StubTrimeshModule:
        @staticmethod
        def Trimesh(*, vertices, faces, process):
            captured["vertices"] = np.asarray(vertices)
            captured["faces"] = np.asarray(faces)
            captured["process"] = process
            return SimpleNamespace(vertices=vertices, faces=faces)

    class StubMesh:
        @staticmethod
        def from_trimesh(mesh, material, smooth):
            captured["smooth"] = smooth
            return SimpleNamespace(mesh=mesh, material=material)

    class StubScene:
        def __init__(self, *args, **kwargs):
            captured["scene_kwargs"] = kwargs
            self.nodes = []

        def add(self, node, pose=None):
            self.nodes.append((node, pose))

    class StubIntrinsicsCamera:
        def __init__(self, **kwargs):
            captured["camera_kwargs"] = kwargs

    class StubDirectionalLight:
        def __init__(self, **kwargs):
            captured["light_kwargs"] = kwargs

    class StubMaterial:
        def __init__(self, **kwargs):
            captured["material_kwargs"] = kwargs

    class StubRenderFlags:
        RGBA = 1
        SKIP_CULL_FACES = 2

    class StubRenderer:
        def render(self, scene, flags):
            captured["flags"] = flags
            return np.full((8, 10, 4), 127, dtype=np.uint8), np.ones((8, 10), dtype=np.float32)

    class StubPyrender:
        Scene = StubScene
        IntrinsicsCamera = StubIntrinsicsCamera
        DirectionalLight = StubDirectionalLight
        MetallicRoughnessMaterial = StubMaterial
        Mesh = StubMesh
        RenderFlags = StubRenderFlags

    monkeypatch.setattr(MeshRgbRenderer, "_ensure_backend", lambda self: (StubPyrender, StubTrimeshModule))
    monkeypatch.setattr(MeshRgbRenderer, "_ensure_renderer", lambda self: StubRenderer())

    faces = np.array([[0, 1, 2]], dtype=np.int32)
    intrinsic = np.array([[20.0, 0.0, 5.0], [0.0, 20.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    vertices = np.array([[-0.2, -0.3, 2.0], [0.2, -0.3, 2.0], [0.0, 0.3, 2.0]], dtype=np.float32)

    renderer = MeshRgbRenderer(faces=faces, image_size=(10, 8), intrinsic=intrinsic)
    override_intrinsic = intrinsic.copy()
    override_intrinsic[0, 0] = 24.0
    rgba = renderer.render_rgba([vertices], intrinsic=override_intrinsic)

    np.testing.assert_allclose(
        captured["vertices"],
        np.array([[-0.2, 0.3, -2.0], [0.2, 0.3, -2.0], [0.0, -0.3, -2.0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(captured["faces"], faces)
    assert captured["process"] is False
    assert captured["smooth"] is True
    assert captured["flags"] == StubRenderFlags.RGBA | StubRenderFlags.SKIP_CULL_FACES
    assert captured["camera_kwargs"]["fx"] == 24.0
    assert rgba.shape == (8, 10, 4)
