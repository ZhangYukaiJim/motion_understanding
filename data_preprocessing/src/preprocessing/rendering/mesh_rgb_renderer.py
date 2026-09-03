from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

if "PYOPENGL_PLATFORM" not in os.environ:
    os.environ["PYOPENGL_PLATFORM"] = "egl"


@dataclass(frozen=True, slots=True)
class MeshRgbRenderConfig:
    znear: float = 0.05
    zfar: float = 50.0
    base_color: tuple[float, float, float, float] = (0.62, 0.65, 0.68, 1.0)
    ambient_light: tuple[float, float, float] = (0.35, 0.35, 0.35)
    directional_light_intensity: float = 2.5


class MeshRgbRenderer:
    """Render camera-aligned MHR meshes as a shaded transparent RGBA image."""

    def __init__(
        self,
        faces: np.ndarray,
        image_size: tuple[int, int],
        intrinsic: np.ndarray,
        config: MeshRgbRenderConfig | None = None,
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
            raise ValueError(f"intrinsic must have shape (3, 3), got {self.intrinsic.shape}")

        self.config = config or MeshRgbRenderConfig()
        if self.config.znear <= 0.0:
            raise ValueError(f"znear must be positive, got {self.config.znear}")
        if self.config.zfar <= self.config.znear:
            raise ValueError(
                f"zfar must be greater than znear, got {self.config.zfar} <= {self.config.znear}"
            )
        if self.config.directional_light_intensity < 0.0:
            raise ValueError(
                "directional_light_intensity must be non-negative, "
                f"got {self.config.directional_light_intensity}"
            )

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
                "pyrender and trimesh are required for shaded mesh rendering. "
                "Install the preprocessing extra and provide an EGL or OSMesa OpenGL backend."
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
                    "Failed to initialize the shaded mesh renderer. Configure an EGL or OSMesa backend."
                ) from exc
        return self._renderer

    def render_rgba(
        self,
        per_person_vertices: list[np.ndarray],
        *,
        intrinsic: np.ndarray | None = None,
    ) -> np.ndarray:
        width, height = self.image_size
        if not per_person_vertices:
            return np.zeros((height, width, 4), dtype=np.uint8)

        render_intrinsic = self.intrinsic if intrinsic is None else np.asarray(intrinsic, dtype=np.float32)
        if render_intrinsic.shape != (3, 3):
            raise ValueError(f"intrinsic must have shape (3, 3), got {render_intrinsic.shape}")

        pyrender, trimesh = self._ensure_backend()
        renderer = self._ensure_renderer()
        scene = pyrender.Scene(
            bg_color=[0.0, 0.0, 0.0, 0.0],
            ambient_light=list(self.config.ambient_light),
        )
        camera = pyrender.IntrinsicsCamera(
            fx=float(render_intrinsic[0, 0]),
            fy=float(render_intrinsic[1, 1]),
            cx=float(render_intrinsic[0, 2]),
            cy=float(render_intrinsic[1, 2]),
            znear=float(self.config.znear),
            zfar=float(self.config.zfar),
        )
        camera_pose = np.eye(4, dtype=np.float32)
        scene.add(camera, pose=camera_pose)
        light = pyrender.DirectionalLight(
            color=np.ones(3, dtype=np.float32),
            intensity=float(self.config.directional_light_intensity),
        )
        scene.add(light, pose=camera_pose)

        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=self.config.base_color,
            metallicFactor=0.0,
            roughnessFactor=0.8,
            alphaMode="OPAQUE",
            doubleSided=True,
        )
        for vertices in per_person_vertices:
            vertices_array = np.asarray(vertices, dtype=np.float32)
            if vertices_array.ndim != 2 or vertices_array.shape[1] != 3:
                raise ValueError(f"vertices must have shape (V, 3), got {vertices_array.shape}")
            vertices_gl = vertices_array.copy()
            vertices_gl[:, 1] *= -1.0
            vertices_gl[:, 2] *= -1.0
            mesh = trimesh.Trimesh(vertices=vertices_gl, faces=self.faces, process=False)
            scene.add(pyrender.Mesh.from_trimesh(mesh, material=material, smooth=True))

        flags = pyrender.RenderFlags.RGBA
        if hasattr(pyrender.RenderFlags, "SKIP_CULL_FACES"):
            flags |= pyrender.RenderFlags.SKIP_CULL_FACES
        rendered = renderer.render(scene, flags=flags)
        color = rendered[0] if isinstance(rendered, tuple) else rendered
        rgba = np.asarray(color, dtype=np.uint8)
        if rgba.shape != (height, width, 4):
            raise ValueError(
                f"RGBA renderer returned {rgba.shape}, expected {(height, width, 4)}"
            )
        return rgba

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.delete()
            self._renderer = None

    def __enter__(self) -> "MeshRgbRenderer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def composite_mesh_rgba(mesh_rgba: np.ndarray, background_rgb: np.ndarray) -> np.ndarray:
    mesh = np.asarray(mesh_rgba)
    background = np.asarray(background_rgb)
    if mesh.ndim != 3 or mesh.shape[2] != 4:
        raise ValueError(f"mesh_rgba must have shape (H, W, 4), got {mesh.shape}")
    if background.shape != mesh.shape[:2] + (3,):
        raise ValueError(
            f"background_rgb must have shape {mesh.shape[:2] + (3,)}, got {background.shape}"
        )
    alpha = mesh[..., 3:4].astype(np.float32) / 255.0
    output = alpha * mesh[..., :3].astype(np.float32) + (1.0 - alpha) * background.astype(np.float32)
    return np.clip(np.round(output), 0.0, 255.0).astype(np.uint8)
