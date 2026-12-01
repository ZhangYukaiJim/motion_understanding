"""Read the MM-Fi SMPL fitting export without importing pickle-specified code."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import math
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np


def sample_window(num_frames, playback_fps, duration_seconds, sample_fps):
    """Sample [0, duration) on an existing video's playback timeline.

    Return the number of frames in the window, selected source indices, and
    requested sample timestamps. Fail rather than shortening an unavailable
    window or selecting the frame at its exclusive end.
    """
    if (
        num_frames < 1
        or not np.isfinite([playback_fps, duration_seconds, sample_fps]).all()
    ):
        raise ValueError("Need finite rates/duration and a nonempty video")
    if (
        min(playback_fps, duration_seconds, sample_fps) <= 0
        or sample_fps > playback_fps
    ):
        raise ValueError("Need positive duration/rates and sampling <= playback FPS")
    rate, duration, sampling = map(
        Fraction, map(str, [playback_fps, duration_seconds, sample_fps])
    )
    window_frames = rate * duration
    if window_frames.denominator != 1 or window_frames > num_frames:
        raise ValueError("Requested window must contain whole available video frames")
    times = [Fraction(i) / sampling for i in range(math.ceil(duration * sampling))]
    indices = np.array([round(t * rate) for t in times], dtype=np.int64)
    if len(set(indices.tolist())) != len(indices) or np.any(indices >= window_frames):
        raise ValueError("Sampling would repeat a frame or exceed the time window")
    return int(window_frames), indices, [float(t) for t in times]


class NumpyExportUnpickler(pickle.Unpickler):
    """Allow only the NumPy constructors used by this particular export."""

    def find_class(self, module, name):
        allowed = {
            (
                "numpy._core.multiarray",
                "_reconstruct",
            ): np._core.multiarray._reconstruct,
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }
        try:
            return allowed[module, name]
        except KeyError:
            raise pickle.UnpicklingError(
                f"Unsupported global: {module}.{name}"
            ) from None


def load_export(path: str | Path) -> dict:
    with Path(path).open("rb") as handle:
        data = NumpyExportUnpickler(handle).load()
    if not isinstance(data, dict) or not isinstance(data.get("meta"), dict):
        raise ValueError("Expected a mapping with meta and sequences")
    sequences = data.get("sequences")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("Expected a nonempty sequences list")
    ids = set()
    for sequence in sequences:
        if not isinstance(sequence, dict):
            raise ValueError("Each sequence must be a mapping")
        identity = sequence["seq_idx"]
        if identity in ids:
            raise ValueError(f"Duplicate seq_idx: {identity}")
        ids.add(identity)
        pose = np.asarray(sequence["pred_pose"])
        if pose.ndim != 2 or pose.shape[1] != 69 or len(pose) < 1:
            raise ValueError("pred_pose must be a nonempty [T, 69] array")
        count = len(pose)
        expected = {
            "pred_pose": (count, 69),
            "pred_global_orient": (count, 3),
            "pred_translation": (count, 3),
            "pred_beta": (1, 10),
            "predicted_keypoints": (count, 17, 3),
        }
        for key, shape in expected.items():
            value = sequence[key]
            if not isinstance(value, np.ndarray) or value.shape != shape:
                raise ValueError(f"{identity}/{key}: expected {shape}")
            if value.dtype.kind != "f" or not np.isfinite(value).all():
                raise ValueError(f"{identity}/{key}: expected finite floating values")
        # GT is inspected only; it is never substituted for predicted geometry.
        for key, value in sequence.items():
            if isinstance(value, np.ndarray) and (
                value.dtype.kind != "f" or not np.isfinite(value).all()
            ):
                raise ValueError(f"{identity}/{key}: invalid numeric array")
    if data["meta"].get("num_tested_sequences", len(sequences)) != len(sequences):
        raise ValueError("Metadata sequence count disagrees with the actual export")
    return data


def export_summary(data: dict) -> dict:
    sequences = data["sequences"]
    return {
        "meta": data["meta"],
        "sequence_count": len(sequences),
        "total_frames": sum(len(x["pred_pose"]) for x in sequences),
        "frame_counts": dict(Counter(str(len(x["pred_pose"])) for x in sequences)),
        "action_counts": dict(sorted(Counter(x["action"] for x in sequences).items())),
        "first_sequence_arrays": {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in sequences[0].items()
            if isinstance(value, np.ndarray)
        },
        "all_arrays_finite": True,
        "mesh_representation": "SMPL axis-angle body pose + root orientation + betas + translation",
        "vertices_in_export": False,
        "source_fps": None,
        "source_camera_intrinsics": None,
    }


class _LegacyChArray:
    """Inert container for a local model's legacy chumpy.Ch array state."""

    def __setstate__(self, state):
        self.state = state


class _LocalSmplUnpickler(NumpyExportUnpickler):
    def find_class(self, module, name):
        from scipy.sparse import csc_matrix

        allowed = {
            ("__builtin__", "set"): set,
            ("builtins", "set"): set,
            ("scipy.sparse.csc", "csc_matrix"): csc_matrix,
            ("scipy.sparse._csc", "csc_matrix"): csc_matrix,
            ("chumpy.ch", "Ch"): _LegacyChArray,
        }
        if (module, name) in allowed:
            return allowed[module, name]
        return super().find_class(module, name)


def load_neutral_smpl(path: str | Path):
    """Use locally supplied model weights, without a chumpy runtime dependency."""
    from smplx import SMPL

    with Path(path).open("rb") as handle:
        data = _LocalSmplUnpickler(handle, encoding="latin1").load()
    if isinstance(data["shapedirs"], _LegacyChArray):
        # Only a concrete stored array is supported, not a chumpy computation graph.
        data["shapedirs"] = data["shapedirs"].state["x"]
    if np.shape(data["v_template"]) != (6890, 3):
        raise ValueError("Expected the 6,890-vertex SMPL body model")
    faces = np.asarray(data["f"])
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= 6890:
        raise ValueError("Invalid SMPL triangle topology")
    return (
        SMPL(str(path), data_struct=SimpleNamespace(**data), gender="neutral")
        .eval()
        .requires_grad_(False)
    )


def smpl_parameters(sequence: dict, condition: str = "pred") -> dict:
    """Select an explicit SMPL fit, with no fallback between prediction and GT."""
    if condition not in {"pred", "gt"}:
        raise ValueError("SMPL condition must be pred or gt")
    names = ["pose", "global_orient", "translation", "beta"]
    missing = [
        f"{condition}_{name}" for name in names if f"{condition}_{name}" not in sequence
    ]
    if missing:
        raise ValueError(f"Missing SMPL parameters: {missing}")
    params = {name: sequence[f"{condition}_{name}"] for name in names}
    pose = params["pose"]
    if (
        not isinstance(pose, np.ndarray)
        or pose.ndim != 2
        or pose.shape[1] != 69
        or len(pose) < 1
    ):
        raise ValueError(f"{condition}_pose must be a nonempty [T, 69] array")
    count = len(pose)
    for name, shape in {
        "pose": (count, 69),
        "global_orient": (count, 3),
        "translation": (count, 3),
        "beta": (1, 10),
    }.items():
        value = params[name]
        if (
            not isinstance(value, np.ndarray)
            or value.shape != shape
            or value.dtype.kind != "f"
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"{condition}_{name}: expected finite float array {shape}")
    if condition == "gt" and count != len(sequence["pred_pose"]):
        raise ValueError("GT and predicted frame counts must match")
    return params


def reconstruct(
    body_model,
    sequence: dict,
    indices: np.ndarray,
    batch_size: int = 24,
    *,
    condition: str = "pred",
):
    """Reconstruct the chosen fit in original order, preserving translations."""
    import torch

    params = smpl_parameters(sequence, condition)
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or not len(indices) or np.any(np.diff(indices) <= 0):
        raise ValueError("Frame indices must be nonempty and strictly increasing")
    if indices.min() < 0 or indices.max() >= len(params["pose"]):
        raise ValueError("Frame index is out of range")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    vertices, joints = [], []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            output = body_model(
                body_pose=torch.from_numpy(params["pose"][selected]).float(),
                global_orient=torch.from_numpy(
                    params["global_orient"][selected]
                ).float(),
                transl=torch.from_numpy(params["translation"][selected]).float(),
                betas=torch.from_numpy(params["beta"])
                .float()
                .expand(len(selected), -1),
            )
            vertices.append(output.vertices.cpu().numpy())
            joints.append(output.joints[:, :24].cpu().numpy())
    vertices, joints = np.concatenate(vertices), np.concatenate(joints)
    if not np.isfinite(vertices).all() or not np.isfinite(joints).all():
        raise ValueError("SMPL produced non-finite geometry")
    return vertices, joints


def apply_display_camera(vertices: np.ndarray, camera: dict) -> np.ndarray:
    """Apply a saved fixed camera identically to predicted and GT geometry."""
    rotation = np.asarray(camera["source_to_camera_rotation_matrix"], dtype=np.float32)
    center = np.asarray(camera["source_center"], dtype=np.float32)
    if rotation.shape != (3, 3) or center.shape != (3,):
        raise ValueError("Invalid saved camera transform")
    vertices = np.asarray(vertices, dtype=np.float32)
    transformed = (vertices - center) @ rotation.T
    transformed += np.array([0, 0, camera["camera_distance"]], dtype=np.float32)
    if not np.isfinite(transformed).all() or np.any(transformed[..., 2] <= 0.05):
        raise ValueError("Invalid or behind-camera geometry")
    return transformed


def display_camera(
    vertices: np.ndarray,
    size: int = 512,
    margin: float = 0.12,
    yaw_degrees: float = 0,
):
    """Fixed virtual camera for a complete y-up SMPL sequence.

    At zero yaw, look from +Z toward -Z in source space. Rotate the complete
    sequence around source +Y before applying the renderer's +Y down/+Z forward
    convention. A 180-degree yaw views the opposite side without reflecting the
    geometry. One transform preserves all frame-to-frame translations.
    """
    vertices = np.asarray(vertices)
    if vertices.ndim != 3 or vertices.shape[-1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite [T, V, 3] vertices")
    if size < 32 or not 0 < margin < 0.5:
        raise ValueError("Invalid display size or margin")
    if not np.isfinite(yaw_degrees):
        raise ValueError("View yaw must be finite")
    low, high = vertices.min(axis=(0, 1)), vertices.max(axis=(0, 1))
    center = (low + high) / 2
    angle = np.deg2rad(yaw_degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    yaw_rotation = np.array(
        [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]], dtype=np.float32
    )
    rotation = np.diag(np.array([1, -1, -1], dtype=np.float32)) @ yaw_rotation
    offsets = (vertices - center) @ rotation.T
    focal = float(size * 1.25)
    limit = size * (0.5 - margin)
    distance = max(
        float(np.max(focal * np.abs(offsets[..., 0]) / limit - offsets[..., 2])),
        float(np.max(focal * np.abs(offsets[..., 1]) / limit - offsets[..., 2])),
        float(-offsets[..., 2].min() + 0.1),
    )
    camera_vertices = offsets + np.array([0, 0, distance], dtype=np.float32)
    intrinsic = np.array(
        [[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]], dtype=np.float32
    )
    return (
        camera_vertices.astype(np.float32),
        intrinsic,
        {
            "source_center": center.tolist(),
            "camera_distance": distance,
            "source_to_camera_rotation_matrix": rotation.tolist(),
            "view_yaw_degrees": yaw_degrees,
            "intrinsic": intrinsic.tolist(),
            "margin": margin,
            "camera_type": "synthetic fixed perspective; source y-up; yaw relative to original +Z view",
        },
    )
