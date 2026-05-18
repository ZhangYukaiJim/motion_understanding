from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

if "PYOPENGL_PLATFORM" not in os.environ:
    os.environ["PYOPENGL_PLATFORM"] = "egl"


@dataclass(frozen=True, slots=True)
class DepthRenderConfig:
    znear: float = 0.05
    zfar: float = 50.0


class MeshDepthRenderer:
    """Renders fused pose-mesh depth maps from calibrated camera intrinsics."""

    def __init__(
        self,
        faces: np.ndarray,
        image_size: tuple[int, int],
        intrinsic: np.ndarray,
        config: DepthRenderConfig | None = None,
    ) -> None:
        self.faces = np.asarray(faces, dtype=np.int32)
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"faces must have shape (F, 3), got {self.faces.shape}")

        width, height = int(image_size[0]), int(image_size[1])
        if width <= 0 or height <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")
        self.image_size = (width, height)

        self.intrinsic = np.asarray(intrinsic, dtype=np.float32)
        if self.intrinsic.shape != (3, 3):
            raise ValueError(
                f"intrinsic must have shape (3, 3), got {self.intrinsic.shape}"
            )

        self.config = config or DepthRenderConfig()
        self._renderer = None
        self._pyrender = None
        self._trimesh = None

    def _ensure_backend(self) -> tuple[object, object]:
        if self._pyrender is not None and self._trimesh is not None:
            return self._pyrender, self._trimesh

        try:
            import pyrender
            import trimesh
        except ImportError as exc:
            raise RuntimeError(
                "pyrender and trimesh are required for pose-mesh depth rendering. "
                "Install the preprocessing extra and ensure an EGL or OSMesa OpenGL backend is available."
            ) from exc

        self._pyrender = pyrender
        self._trimesh = trimesh
        return pyrender, trimesh

    def _ensure_renderer(self):
        pyrender, _ = self._ensure_backend()
        if self._renderer is None:
            width, height = self.image_size
            try:
                self._renderer = pyrender.OffscreenRenderer(
                    viewport_width=width,
                    viewport_height=height,
                    point_size=1.0,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Failed to initialize pyrender offscreen renderer. "
                    "Ensure a headless OpenGL backend is available, typically with "
                    "PYOPENGL_PLATFORM=egl on GPU hosts or osmesa on CPU hosts."
                ) from exc
        return self._renderer

    def render(self, per_person_vertices: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        width, height = self.image_size
        if not per_person_vertices:
            depth = np.zeros((height, width), dtype=np.float32)
            mask = np.zeros((height, width), dtype=np.uint8)
            return depth, mask

        pyrender, trimesh = self._ensure_backend()
        renderer = self._ensure_renderer()

        scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0], ambient_light=[1.0, 1.0, 1.0])
        camera = pyrender.IntrinsicsCamera(
            fx=float(self.intrinsic[0, 0]),
            fy=float(self.intrinsic[1, 1]),
            cx=float(self.intrinsic[0, 2]),
            cy=float(self.intrinsic[1, 2]),
            znear=float(self.config.znear),
            zfar=float(self.config.zfar),
        )
        scene.add(camera, pose=np.eye(4, dtype=np.float32))

        for vertices in per_person_vertices:
            vertices_array = np.asarray(vertices, dtype=np.float32)
            if vertices_array.ndim != 2 or vertices_array.shape[1] != 3:
                raise ValueError(
                    f"vertices must have shape (V, 3), got {vertices_array.shape}"
                )
            vertices_gl = vertices_array.copy()
            # Convert OpenCV camera coordinates (+x right, +y down, +z forward)
            # to OpenGL/pyrender camera coordinates (+x right, +y up, +z backward).
            # This is a 180 degree rotation around the x-axis, so face winding stays valid.
            vertices_gl[:, 1] *= -1.0
            vertices_gl[:, 2] *= -1.0
            mesh = trimesh.Trimesh(vertices=vertices_gl, faces=self.faces, process=False)
            material = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=(1.0, 1.0, 1.0, 1.0),
                metallicFactor=0.0,
                alphaMode="OPAQUE",
                doubleSided=True,
            )
            scene.add(pyrender.Mesh.from_trimesh(mesh, material=material, smooth=False))

        render_flags = pyrender.RenderFlags.DEPTH_ONLY
        if hasattr(pyrender.RenderFlags, "SKIP_CULL_FACES"):
            render_flags |= pyrender.RenderFlags.SKIP_CULL_FACES
        depth = renderer.render(scene, flags=render_flags)
        depth = np.asarray(depth, dtype=np.float32)
        depth[~np.isfinite(depth)] = 0.0
        mask = (depth > 0.0).astype(np.uint8)
        return depth, mask

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.delete()
            self._renderer = None

    def __enter__(self) -> "MeshDepthRenderer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
