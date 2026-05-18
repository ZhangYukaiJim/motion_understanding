from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Iterator

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):  # type: ignore[no-redef]
        return iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
if str(PREPROCESSING_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_SRC_ROOT))

from preprocessing.pipeline.pose_image_writer import PoseImageFrameWriter, WriterConfig  # noqa: E402
from preprocessing.rendering import DepthRenderConfig, MeshDepthRenderer, extract_mhr_faces, load_mhr_model  # noqa: E402
from preprocess_video_dataset import (  # noqa: E402
    DEFAULT_CHECKPOINT_ROOT,
    DEPTH_PIPELINE_VERSION,
    JsonlLogger,
    atomic_write_json,
    load_manifest,
    manifest_path,
    utc_now_iso,
)
from validate_pose_image_dataset import load_json, validate_video_dir  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Patch existing pose-image datasets with rendered pose depth maps.",
    )
    parser.add_argument("--output-root", type=Path, required=True, help="Existing dataset output root.")
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=DEFAULT_CHECKPOINT_ROOT,
        help="SAM-3D-Body checkpoint root used to load the MHR mesh topology.",
    )
    parser.add_argument("--sequence-id", default=None, help="Optional sequence filter.")
    parser.add_argument("--video-id", default=None, help="Optional single video filter; requires --sequence-id.")
    parser.add_argument("--device", default="cuda", help="Device used to load the SAM-3D-Body checkpoint.")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite existing depth.npz files.")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on the number of frame directories processed per video.",
    )
    parser.add_argument("--depth-znear", type=float, default=0.05, help="Depth renderer near plane in meters.")
    parser.add_argument("--depth-zfar", type=float, default=50.0, help="Depth renderer far plane in meters.")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.video_id is not None and args.sequence_id is None:
        parser.error("--video-id requires --sequence-id")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be >= 1 when provided")
    if args.depth_znear <= 0:
        parser.error("--depth-znear must be > 0")
    if args.depth_zfar <= args.depth_znear:
        parser.error("--depth-zfar must be greater than --depth-znear")
    return args


def iter_video_dirs(output_root: Path, sequence_id: str | None, video_id: str | None) -> Iterator[Path]:
    if video_id is not None:
        yield (output_root / sequence_id / video_id).resolve()
        return

    manifest_file = manifest_path(output_root)
    if manifest_file.exists():
        manifest = load_manifest(output_root)
        for video_meta in manifest.get("videos", []):
            if sequence_id is not None and video_meta.get("sequence_id") != sequence_id:
                continue
            yield (output_root / video_meta["sequence_id"] / video_meta["video_id"]).resolve()
        return

    sequence_dirs = [output_root / sequence_id] if sequence_id is not None else sorted(output_root.iterdir())
    for sequence_dir in sequence_dirs:
        if not sequence_dir.exists() or not sequence_dir.is_dir() or sequence_dir.name.startswith("_"):
            continue
        for child in sorted(sequence_dir.iterdir()):
            if child.is_dir() and (child / "video_meta.json").exists():
                yield child.resolve()


def load_intrinsic_from_camera(camera_payload: dict[str, Any]) -> np.ndarray:
    if camera_payload.get("panoptic_calibration") is not None:
        return np.asarray(camera_payload["panoptic_calibration"]["K_color"], dtype=np.float32)
    if camera_payload.get("intrinsic") is not None:
        return np.asarray(camera_payload["intrinsic"], dtype=np.float32)
    raise KeyError("camera.json does not contain panoptic_calibration.K_color or intrinsic")


def load_world_vertices_from_pose(pose_path: Path) -> list[np.ndarray]:
    with np.load(pose_path, allow_pickle=False) as pose_npz:
        if "pred_vertices" not in pose_npz.files or "pred_cam_t" not in pose_npz.files:
            raise KeyError(f"Depth patch requires pred_vertices and pred_cam_t in {pose_path}")
        vertices = np.asarray(pose_npz["pred_vertices"], dtype=np.float32)
        cam_t = np.asarray(pose_npz["pred_cam_t"], dtype=np.float32)
    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise ValueError(f"pred_vertices must have shape (P, V, 3), got {vertices.shape}")
    cam_t = cam_t.reshape(vertices.shape[0], -1)
    if cam_t.shape[1] < 3:
        raise ValueError(f"pred_cam_t must provide xyz translation, got {cam_t.shape}")
    cam_t = cam_t[:, :3]
    return [vertices[idx] + cam_t[idx][None, :] for idx in range(vertices.shape[0])]


def patch_video_depth(
    video_dir: Path,
    *,
    writer: PoseImageFrameWriter,
    output_root: Path,
    faces: np.ndarray,
    znear: float,
    zfar: float,
    max_frames: int | None,
) -> dict[str, Any]:
    video_meta_path = video_dir / "video_meta.json"
    video_meta = load_json(video_meta_path)
    resolution = tuple(int(value) for value in video_meta["resolution"])
    logger = JsonlLogger(output_root / "_logs" / f"{video_dir.name}.jsonl")
    logger.write("depth_patch_started", sequence_id=video_dir.parent.name, video_id=video_dir.name)

    frames_dir = video_dir / "frames"
    frame_dirs = sorted(path for path in frames_dir.iterdir() if path.is_dir()) if frames_dir.exists() else []
    if max_frames is not None:
        frame_dirs = frame_dirs[:max_frames]

    renderer: MeshDepthRenderer | None = None
    depth_frames = 0
    try:
        progress = tqdm(
            frame_dirs,
            total=len(frame_dirs),
            desc=video_dir.name,
            unit="frame",
        )
        for frame_dir in progress:
            depth_path = frame_dir / "depth.npz"
            if depth_path.exists() and not writer.config.overwrite:
                depth_frames += 1
                logger.write(
                    "frame_depth_skipped_existing",
                    sequence_id=video_dir.parent.name,
                    video_id=video_dir.name,
                    frame_index=int(frame_dir.name),
                )
                continue

            camera_payload = load_json(frame_dir / "camera.json")
            intrinsic = load_intrinsic_from_camera(camera_payload)
            if renderer is None:
                renderer = MeshDepthRenderer(
                    faces=faces,
                    image_size=resolution,
                    intrinsic=intrinsic,
                    config=DepthRenderConfig(znear=znear, zfar=zfar),
                )

            vertices = load_world_vertices_from_pose(frame_dir / "mhr_pose.npz")
            depth_image, depth_mask = renderer.render(vertices)
            writer.write_depth(frame_dir, depth_image, depth_mask, expected_resolution=resolution)
            depth_frames += 1
            logger.write(
                "frame_depth_written",
                sequence_id=video_dir.parent.name,
                video_id=video_dir.name,
                frame_index=int(frame_dir.name),
                depth_path=str(depth_path),
            )
    except Exception as exc:
        logger.write(
            "frame_depth_failed",
            sequence_id=video_dir.parent.name,
            video_id=video_dir.name,
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        if renderer is not None:
            renderer.close()

    all_frame_dirs = sorted(path for path in frames_dir.iterdir() if path.is_dir()) if frames_dir.exists() else []
    full_depth_frames = sum(1 for frame_dir in all_frame_dirs if (frame_dir / "depth.npz").exists())
    video_meta["depth_frames"] = int(full_depth_frames)
    considered_frames = len(frame_dirs)
    video_meta["depth_skipped_frames"] = int(max(len(all_frame_dirs) - full_depth_frames, 0))
    if full_depth_frames == len(all_frame_dirs):
        video_meta["depth_pipeline_version"] = DEPTH_PIPELINE_VERSION
    else:
        video_meta.pop("depth_pipeline_version", None)
    video_meta["updated_at"] = utc_now_iso()
    atomic_write_json(video_meta_path, video_meta)
    validate_video_dir(video_dir)
    logger.write(
        "video_depth_finished",
        sequence_id=video_dir.parent.name,
        video_id=video_dir.name,
        depth_frames=full_depth_frames,
        processed_frames=considered_frames,
    )
    return video_meta


def rewrite_manifest_depth(output_root: Path, updated_videos: list[dict[str, Any]]) -> None:
    manifest = load_manifest(output_root)
    videos_by_key = {
        (entry.get("sequence_id"), entry.get("video_id")): dict(entry)
        for entry in manifest.get("videos", [])
    }
    for video_meta in updated_videos:
        videos_by_key[(video_meta["sequence_id"], video_meta["video_id"])] = video_meta
    manifest["output_root"] = str(output_root)
    manifest["pipeline_version"] = manifest.get("pipeline_version")
    manifest["updated_at"] = utc_now_iso()
    manifest["videos"] = sorted(videos_by_key.values(), key=lambda item: (item["sequence_id"], item["video_id"]))
    if manifest["videos"] and all(entry.get("depth_pipeline_version") == DEPTH_PIPELINE_VERSION for entry in manifest["videos"]):
        manifest["depth_pipeline_version"] = DEPTH_PIPELINE_VERSION
    else:
        manifest["depth_pipeline_version"] = None
    atomic_write_json(manifest_path(output_root), manifest)


def run(args: argparse.Namespace) -> int:
    output_root = args.output_root.expanduser().resolve()
    if not output_root.exists():
        raise FileNotFoundError(f"Output root not found: {output_root}")

    model = load_mhr_model(args.checkpoint_root, repo_root=REPO_ROOT, device=args.device)
    faces = extract_mhr_faces(model)
    writer = PoseImageFrameWriter(output_root, config=WriterConfig(overwrite=args.overwrite, render_depth=True))

    updated_videos: list[dict[str, Any]] = []
    for video_dir in iter_video_dirs(output_root, args.sequence_id, args.video_id):
        updated_videos.append(
            patch_video_depth(
                video_dir,
                writer=writer,
                output_root=output_root,
                faces=faces,
                znear=args.depth_znear,
                zfar=args.depth_zfar,
                max_frames=args.max_frames,
            )
        )

    if not updated_videos:
        raise FileNotFoundError(f"No matching video outputs found under {output_root}")

    rewrite_manifest_depth(output_root, updated_videos)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
