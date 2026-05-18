from __future__ import annotations

import importlib
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from preprocessing.detectors.sam3d_body import Sam3DCheckpointPaths


def _to_numpy_faces(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[1] != 3:
        return None
    return array.astype(np.int32, copy=False)


def extract_mhr_faces(model_or_estimator: Any) -> np.ndarray:
    """Extract the fixed MHR face topology from SAM-3D-Body objects."""

    queue: deque[Any] = deque([model_or_estimator])
    seen_ids: set[int] = set()

    while queue:
        candidate = queue.popleft()
        candidate_id = id(candidate)
        if candidate_id in seen_ids:
            continue
        seen_ids.add(candidate_id)

        faces = _to_numpy_faces(candidate)
        if faces is not None:
            return faces

        for attr in ("faces", "model", "head_pose", "mhr", "mhr_model"):
            if hasattr(candidate, attr):
                queue.append(getattr(candidate, attr))

    raise RuntimeError(
        "Unable to locate MHR mesh faces on the loaded SAM-3D-Body model. "
        "Update extract_mhr_faces() to match the vendored model structure."
    )


def load_mhr_model(
    checkpoint_root: str | Path,
    *,
    repo_root: str | Path,
    device: str = "cuda",
) -> Any:
    checkpoints = Sam3DCheckpointPaths.resolve(checkpoint_root)
    sam3d_root = Path(repo_root).expanduser().resolve() / "data_preprocessing" / "third_party" / "sam-3d-body"
    sam3d_path = str(sam3d_root)
    if sam3d_path not in sys.path:
        sys.path.insert(0, sam3d_path)

    build_models = importlib.import_module("sam_3d_body.build_models")
    model, _model_cfg = build_models.load_sam_3d_body(
        checkpoint_path=str(checkpoints.checkpoint_path),
        device=device,
        mhr_path=str(checkpoints.mhr_model_path),
    )
    return model
