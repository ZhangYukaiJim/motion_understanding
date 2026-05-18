from __future__ import annotations

import argparse
import hashlib
import json
import numpy as np
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):  # type: ignore[no-redef]
        return iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
if str(PREPROCESSING_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_SRC_ROOT))

from preprocessing.datasets.panoptic_kinect import (  # noqa: E402
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_SEQUENCE_ID,
    DEFAULT_VIDEOS_DIR,
    VIDEO_GLOB,
    PanopticKinectDataset,
)
from preprocessing.detectors.sam3d_body import SAM3DBodyWrapper  # noqa: E402
from preprocessing.pipeline.pose_image_writer import (  # noqa: E402
    PoseImageFrameWriter,
    WriterConfig,
)
from preprocessing.rendering import (  # noqa: E402
    DepthRenderConfig,
    MeshDepthRenderer,
    extract_mhr_faces,
)
from validate_pose_image_dataset import validate_video_dir  # noqa: E402


DEFAULT_OUTPUT_ROOT = Path("/opt/data/panoptic_office1_pose")
DEFAULT_CHECKPOINT_ROOT = Path("/opt/data/SAM_3dbody_checkpoints")
DEFAULT_HASH_LIMIT_BYTES = 512 * 1024 * 1024
PIPELINE_VERSION = "pose_image_preprocess_v2"
DEPTH_PIPELINE_VERSION = "pose_depth_v1"
CANONICAL_SOURCE_KEY = "panoptic_kinect_office1"
SOURCE_ALIASES = {
    CANONICAL_SOURCE_KEY: CANONICAL_SOURCE_KEY,
    "panoptic_office1": CANONICAL_SOURCE_KEY,
}


@dataclass(frozen=True, slots=True)
class SourceBundle:
    dataset: PanopticKinectDataset
    source_key: str


def render_depth_default_for_source(_source_key: str) -> bool:
    return True


def frame_has_depth(frame_dir: Path) -> bool:
    return (frame_dir / "depth.npz").exists()


def build_world_vertices(pose_arrays: dict[str, Any]) -> list[np.ndarray]:
    if "pred_vertices" not in pose_arrays or "pred_cam_t" not in pose_arrays:
        raise KeyError("Depth rendering requires pred_vertices and pred_cam_t pose fields")

    vertices = np.asarray(pose_arrays["pred_vertices"], dtype=np.float32)
    cam_t = np.asarray(pose_arrays["pred_cam_t"], dtype=np.float32)
    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise ValueError(f"pred_vertices must have shape (P, V, 3), got {vertices.shape}")
    cam_t = cam_t.reshape(vertices.shape[0], -1)
    if cam_t.shape[1] < 3:
        raise ValueError(f"pred_cam_t must provide xyz translation, got {cam_t.shape}")
    cam_t = cam_t[:, :3]
    return [vertices[idx] + cam_t[idx][None, :] for idx in range(vertices.shape[0])]


def build_depth_renderer(
    *,
    detector: SAM3DBodyWrapper,
    image_size: tuple[int, int],
    intrinsic: np.ndarray,
    znear: float,
    zfar: float,
) -> MeshDepthRenderer:
    faces = extract_mhr_faces(detector._load_estimator())
    return MeshDepthRenderer(
        faces=faces,
        image_size=image_size,
        intrinsic=intrinsic,
        config=DepthRenderConfig(znear=znear, zfar=zfar),
    )


def build_panoptic_source(args: argparse.Namespace) -> SourceBundle:
    dataset = PanopticKinectDataset(
        videos_dir=args.videos_dir,
        calibration_path=args.calibration,
        sequence_id=args.sequence_id,
        video_glob=args.video_glob,
    )
    return SourceBundle(dataset=dataset, source_key=CANONICAL_SOURCE_KEY)


SOURCE_REGISTRY: dict[str, Any] = {
    CANONICAL_SOURCE_KEY: build_panoptic_source,
}


class JsonlLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **payload: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=False)
            handle.write("\n")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent,
        suffix=".json",
        mode="w",
        encoding="utf-8",
        delete=False,
    ) as tmp:
        json.dump(payload, tmp, indent=2, sort_keys=False)
        tmp.write("\n")
        temp_path = Path(tmp.name)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def maybe_sha256(path: Path, *, limit_bytes: int = DEFAULT_HASH_LIMIT_BYTES) -> tuple[str | None, str | None]:
    size_bytes = path.stat().st_size
    if size_bytes > limit_bytes:
        return None, f"skipped_sha256_file_too_large>{limit_bytes}"

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest(), None


def build_source_bundle(args: argparse.Namespace) -> SourceBundle:
    source_key = SOURCE_ALIASES[args.source]
    builder = SOURCE_REGISTRY.get(source_key)
    if builder is None:
        raise KeyError(f"Unsupported source key: {args.source}")
    return builder(args)


def build_parser(*, fixed_source: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess registered video datasets into pose-image training artifacts.",
    )
    if fixed_source is None:
        parser.add_argument(
            "--source",
            required=True,
            choices=sorted(SOURCE_ALIASES.keys()),
            help="Registered dataset source key.",
        )
    else:
        parser.set_defaults(source=fixed_source)
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=DEFAULT_VIDEOS_DIR,
        help="Directory containing source videos.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help="Panoptic Kinect calibration JSON path.",
    )
    parser.add_argument(
        "--sequence-id",
        default=DEFAULT_SEQUENCE_ID,
        help="Sequence identifier written into output metadata.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root for the pose-image dataset.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=DEFAULT_CHECKPOINT_ROOT,
        help="SAM-3D-Body checkpoint root directory.",
    )
    parser.add_argument("--device", default="cuda", help="Inference device passed to SAM-3D-Body.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite already-complete frame directories and metadata.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of decoded source frames to consider, including frame 0 background.",
    )
    parser.add_argument(
        "--video-glob",
        default=VIDEO_GLOB,
        help="Glob used to discover videos within --videos-dir.",
    )
    parser.add_argument(
        "--bbox-thresh",
        type=float,
        default=0.5,
        help="Detector bbox score threshold.",
    )
    parser.add_argument(
        "--nms-thresh",
        type=float,
        default=0.3,
        help="Detector NMS threshold.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality used for frame and background images.",
    )
    parser.add_argument(
        "--render-depth",
        action=argparse.BooleanOptionalAction,
        default=render_depth_default_for_source(fixed_source or CANONICAL_SOURCE_KEY),
        help="Render pose-mesh depth maps into depth.npz per kept frame.",
    )
    parser.add_argument(
        "--depth-znear",
        type=float,
        default=0.05,
        help="Near clipping plane in meters for pose depth rendering.",
    )
    parser.add_argument(
        "--depth-zfar",
        type=float,
        default=50.0,
        help="Far clipping plane in meters for pose depth rendering.",
    )
    return parser


def parse_args(argv: list[str] | None = None, *, fixed_source: str | None = None) -> argparse.Namespace:
    parser = build_parser(fixed_source=fixed_source)
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be >= 1 when provided")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be in [1, 100]")
    if args.depth_znear <= 0:
        parser.error("--depth-znear must be > 0")
    if args.depth_zfar <= args.depth_znear:
        parser.error("--depth-zfar must be greater than --depth-znear")
    return args


def manifest_path(output_root: Path) -> Path:
    return output_root / "manifest.json"


def load_manifest(output_root: Path) -> dict[str, Any]:
    path = manifest_path(output_root)
    if not path.exists():
        return {
            "output_root": str(output_root),
            "pipeline_version": PIPELINE_VERSION,
            "depth_pipeline_version": None,
            "updated_at": utc_now_iso(),
            "videos": [],
        }
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Manifest must be a JSON object: {path}")
    payload.setdefault("videos", [])
    return payload


def update_manifest(output_root: Path, video_meta: dict[str, Any]) -> None:
    manifest = load_manifest(output_root)
    videos = [
        entry
        for entry in manifest.get("videos", [])
        if not (
            entry.get("sequence_id") == video_meta["sequence_id"]
            and entry.get("video_id") == video_meta["video_id"]
        )
    ]
    videos.append(video_meta)
    videos.sort(key=lambda item: (item.get("sequence_id", ""), item.get("video_id", "")))
    manifest["output_root"] = str(output_root)
    manifest["pipeline_version"] = PIPELINE_VERSION
    manifest["depth_pipeline_version"] = video_meta.get("depth_pipeline_version")
    manifest["updated_at"] = utc_now_iso()
    manifest["videos"] = videos
    atomic_write_json(manifest_path(output_root), manifest)


def output_video_dir(output_root: Path, sequence_id: str, video_id: str) -> Path:
    return output_root / sequence_id / video_id


def count_complete_frame_dirs(
    video_dir: Path,
    writer: PoseImageFrameWriter,
    *,
    require_depth: bool = False,
) -> int:
    frames_dir = video_dir / "frames"
    if not frames_dir.exists():
        return 0
    count = 0
    for child in sorted(frames_dir.iterdir()):
        if not child.is_dir():
            continue
        try:
            frame_index = int(child.name)
        except ValueError:
            continue
        if writer.is_frame_complete(video_dir, frame_index, require_depth=require_depth):
            count += 1
    return count


def write_video_meta(video_dir: Path, payload: dict[str, Any]) -> Path:
    path = video_dir / "video_meta.json"
    atomic_write_json(path, payload)
    return path


def build_video_meta(
    *,
    sequence_id: str,
    video_id: str,
    video_path: Path,
    fps: float,
    resolution: tuple[int, int],
    total_frames: int,
    inference_frames_considered: int,
    kept_frames: int,
    max_frames: int | None,
    source_sha256: str | None,
    source_sha256_skipped_reason: str | None,
    calibration_path: Path,
    depth_pipeline_version: str | None = None,
    depth_frames: int | None = None,
) -> dict[str, Any]:
    payload = {
        "sequence_id": sequence_id,
        "video_id": video_id,
        "video_uri": str(video_path),
        "fps": float(fps),
        "resolution": [int(resolution[0]), int(resolution[1])],
        "total_frames": int(total_frames),
        "background_frame_index": 0,
        "inference_start_frame_index": 1,
        "inference_frames_considered": int(inference_frames_considered),
        "kept_frames": int(kept_frames),
        "skipped_frames": int(inference_frames_considered - kept_frames),
        "max_frames": None if max_frames is None else int(max_frames),
        "source_sha256": source_sha256,
        "source_sha256_skipped_reason": source_sha256_skipped_reason,
        "calibration_path": str(calibration_path),
        "pipeline_version": PIPELINE_VERSION,
        "updated_at": utc_now_iso(),
    }
    if depth_pipeline_version is not None:
        payload["depth_pipeline_version"] = depth_pipeline_version
        payload["depth_frames"] = int(0 if depth_frames is None else depth_frames)
        payload["depth_skipped_frames"] = int(inference_frames_considered - payload["depth_frames"])
    return payload


def process_video(
    *,
    source: Any,
    output_root: Path,
    writer: PoseImageFrameWriter,
    detector: SAM3DBodyWrapper,
    calibration_path: Path,
    max_frames: int | None,
    bbox_thresh: float,
    nms_thresh: float,
    render_depth: bool,
    depth_znear: float,
    depth_zfar: float,
) -> dict[str, Any]:
    video_dir = output_video_dir(output_root, source.sequence_id, source.video_id)
    video_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(output_root / "_logs" / f"{source.video_id}.jsonl")

    logger.write(
        "video_started",
        sequence_id=source.sequence_id,
        video_id=source.video_id,
        video_uri=str(source.video_path),
        output_dir=str(video_dir),
        max_frames=max_frames,
    )

    background_rgb = source.frame_reader().read_frame(0)
    writer.write_background(video_dir, background_rgb)
    logger.write(
        "background_ready",
        sequence_id=source.sequence_id,
        video_id=source.video_id,
        frame_index=0,
        background_path=str(video_dir / "background.jpg"),
    )

    stop_index = max_frames if max_frames is not None else None
    inference_frames_considered = max(
        0,
        (min(source.metadata.frame_count, max_frames) if max_frames is not None else source.metadata.frame_count) - 1,
    )

    frame_iterator = source.frame_reader().iter_frames(start_index=1, stop_index=stop_index)
    progress = tqdm(
        frame_iterator,
        total=inference_frames_considered,
        desc=source.video_id,
        unit="frame",
    )
    depth_renderer: MeshDepthRenderer | None = None
    for frame in progress:
        if writer.is_frame_complete(video_dir, frame.index, require_depth=render_depth) and not writer.config.overwrite:
            logger.write(
                "frame_skipped_existing",
                sequence_id=source.sequence_id,
                video_id=source.video_id,
                frame_index=frame.index,
            )
            continue

        try:
            detections = detector.process_image(
                frame.rgb,
                intrinsic=source.intrinsic,
                bbox_thr=bbox_thresh,
                nms_thr=nms_thresh,
                use_mask=False,
            )
            if not detections:
                logger.write(
                    "frame_skipped_no_detections",
                    sequence_id=source.sequence_id,
                    video_id=source.video_id,
                    frame_index=frame.index,
                )
                continue

            pose_arrays = detector.stack_pose_arrays(detections)
            detection_record = detector.build_detection_record(
                detections,
                frame_index=frame.index,
                video_uri=str(source.video_path),
            )
            camera_block = detector.build_camera_block(
                detections,
                image_size=source.metadata.image_size,
                intrinsic=source.intrinsic,
                panoptic_calibration=source.panoptic_calibration,
            )
            write_result = writer.write_frame(
                video_dir,
                frame.index,
                frame.rgb,
                pose_arrays,
                detection_record,
                camera_block,
            )
            if render_depth:
                if depth_renderer is None:
                    depth_renderer = build_depth_renderer(
                        detector=detector,
                        image_size=source.metadata.image_size,
                        intrinsic=source.intrinsic,
                        znear=depth_znear,
                        zfar=depth_zfar,
                    )
                world_vertices = build_world_vertices(pose_arrays)
                depth_image, depth_mask = depth_renderer.render(world_vertices)
                writer.write_depth(
                    write_result.frame_dir,
                    depth_image,
                    depth_mask,
                    expected_resolution=source.metadata.image_size,
                )
            logger.write(
                "frame_written",
                sequence_id=source.sequence_id,
                video_id=source.video_id,
                frame_index=frame.index,
                frame_dir=str(write_result.frame_dir),
                num_persons=int(detection_record["num_persons"]),
                written=write_result.written,
            )
        except Exception as exc:
            logger.write(
                "frame_failed",
                sequence_id=source.sequence_id,
                video_id=source.video_id,
                frame_index=frame.index,
                error_type=type(exc).__name__,
                error=str(exc),
                traceback=traceback.format_exc(),
            )

    if depth_renderer is not None:
        depth_renderer.close()

    kept_frames = count_complete_frame_dirs(video_dir, writer, require_depth=False)
    depth_frames = 0
    if render_depth:
        frames_dir = video_dir / "frames"
        if frames_dir.exists():
            depth_frames = sum(
                1 for child in frames_dir.iterdir() if child.is_dir() and frame_has_depth(child)
            )
    source_sha256, sha_reason = maybe_sha256(source.video_path)
    video_meta = build_video_meta(
        sequence_id=source.sequence_id,
        video_id=source.video_id,
        video_path=source.video_path,
        fps=source.metadata.fps,
        resolution=source.metadata.image_size,
        total_frames=source.metadata.frame_count,
        inference_frames_considered=inference_frames_considered,
        kept_frames=kept_frames,
        max_frames=max_frames,
        source_sha256=source_sha256,
        source_sha256_skipped_reason=sha_reason,
        calibration_path=calibration_path,
        depth_pipeline_version=(DEPTH_PIPELINE_VERSION if render_depth else None),
        depth_frames=depth_frames,
    )
    write_video_meta(video_dir, video_meta)
    validation_summary = validate_video_dir(video_dir)
    logger.write(
        "video_validated",
        sequence_id=source.sequence_id,
        video_id=source.video_id,
        checked_frames=validation_summary["checked_frames"],
    )
    logger.write(
        "video_finished",
        sequence_id=source.sequence_id,
        video_id=source.video_id,
        kept_frames=kept_frames,
        skipped_frames=video_meta["skipped_frames"],
    )
    return video_meta


def run(args: argparse.Namespace) -> int:
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    calibration_path = args.calibration.expanduser().resolve()

    source_bundle = build_source_bundle(args)
    writer = PoseImageFrameWriter(
        output_root,
        config=WriterConfig(
            jpeg_quality=args.jpeg_quality,
            overwrite=args.overwrite,
            render_depth=args.render_depth,
        ),
    )
    detector = SAM3DBodyWrapper(
        checkpoint_root=args.checkpoint_root,
        repo_root=REPO_ROOT,
        device=args.device,
        bbox_thr=args.bbox_thresh,
        nms_thr=args.nms_thresh,
        use_mask=False,
    )

    sources = list(source_bundle.dataset.iter_sources())
    if not sources:
        raise FileNotFoundError(
            f"No videos found for --video-glob {args.video_glob!r} in {args.videos_dir}"
        )

    for source in sources:
        try:
            video_meta = process_video(
                source=source,
                output_root=output_root,
                writer=writer,
                detector=detector,
                calibration_path=calibration_path,
                max_frames=args.max_frames,
                bbox_thresh=args.bbox_thresh,
                nms_thresh=args.nms_thresh,
                render_depth=args.render_depth,
                depth_znear=args.depth_znear,
                depth_zfar=args.depth_zfar,
            )
        except Exception as exc:
            logger = JsonlLogger(output_root / "_logs" / f"{source.video_id}.jsonl")
            logger.write(
                "video_failed",
                sequence_id=source.sequence_id,
                video_id=source.video_id,
                error_type=type(exc).__name__,
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            raise
        update_manifest(output_root, video_meta)

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
