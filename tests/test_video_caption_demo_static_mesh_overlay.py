from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / ".tmp/video_caption_demo_phase1/run_inference.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("video_caption_demo_runner", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_static_mesh_overlay_changes_only_visible_valid_mesh_pixels(tmp_path: Path) -> None:
    runner = _load_runner()
    video_dir = tmp_path / "video"
    frame_dir = video_dir / "frames" / "000001"
    frame_dir.mkdir(parents=True)

    static = np.full((12, 16, 3), (30, 60, 90), dtype=np.uint8)
    assert cv2.imwrite(str(video_dir / "background_static.jpg"), static)
    assert cv2.imwrite(str(frame_dir / "frame.jpg"), np.full_like(static, 180))

    visible = np.zeros((1, 12, 16), dtype=np.uint8)
    visible[:, 2:10, 3:13] = 1
    np.savez_compressed(frame_dir / "segmentation_masks.npz", masks=visible)

    depth = np.full((12, 16), np.nan, dtype=np.float32)
    depth_mask = np.zeros((12, 16), dtype=np.uint8)
    depth[1:11, 2:14] = 2.0
    depth_mask[1:11, 2:14] = 1
    np.savez_compressed(frame_dir / "depth.npz", depth=depth, mask=depth_mask)

    output_paths = runner.prepare_native_condition_images(
        [{"frame_dir": str(frame_dir)}],
        setting="native_static_mesh_overlay",
    )

    assert output_paths == [frame_dir / "native_static_mesh_overlay.png"]
    output = cv2.imread(str(output_paths[0]), cv2.IMREAD_COLOR)
    decoded_static = cv2.imread(str(video_dir / "background_static.jpg"), cv2.IMREAD_COLOR)
    support = (visible[0] > 0) & (depth_mask > 0) & np.isfinite(depth) & (depth > 0)
    changed = np.any(output != decoded_static, axis=2)
    assert np.any(changed)
    assert not np.any(changed & ~support)
    assert output.shape == decoded_static.shape
