from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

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

from preprocess_video_dataset import JsonlLogger, atomic_write_json, utc_now_iso  # noqa: E402
from validate_pose_image_dataset import validate_video_dir  # noqa: E402

from preprocessing.datasets import PersonInContextDataset  # noqa: E402
from preprocessing.datasets.person_in_context import _load_rgb_image_allow_truncated  # noqa: E402
from preprocessing.detectors.sam3d_body import SAM3DBodyWrapper  # noqa: E402
from preprocessing.pipeline import build_mask_fill_background  # noqa: E402
from preprocessing.pipeline.pose_image_writer import PoseImageFrameWriter, WriterConfig  # noqa: E402


DEFAULT_INPUT_ROOT = Path("/opt/data/person-in-context-sample")
DEFAULT_OUTPUT_ROOT = Path("/opt/data/person_in_context_pose")
DEFAULT_CHECKPOINT_ROOT = Path("/opt/data/SAM_3dbody_checkpoints")
DEFAULT_SAM3_CHECKPOINT = Path("/opt/data/SAM3_checkpoint")
PIPELINE_VERSION = "person_in_context_pose_preprocess_v1"
SEGMENTATION_MASK_PIPELINE_VERSION = "sam3_segmentation_masks_v1"
CAMERA_PIPELINE_VERSION = "moge2_intrinsics_v1"
BACKGROUND_PIPELINE_VERSION = "mask_fill_placeholder_v1"
BACKGROUND_WARNING = (
    "Placeholder mask-fill background. Replace with object-removal output before formal training."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess Person in Context images into the pose-image dataset layout.",
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--sam3-checkpoint", type=Path, default=DEFAULT_SAM3_CHECKPOINT)
    parser.add_argument("--moge-path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--image-glob", default="*.jpg")
    parser.add_argument("--sequence-id", default="person_in_context_sample")
    parser.add_argument("--image-subdir", default="img")
    parser.add_argument("--annotation-subdir", default="ann")
    parser.add_argument("--max-images-per-split", type=int, default=None)
    parser.add_argument("--bbox-thresh", type=float, default=0.5)
    parser.add_argument("--nms-thresh", type=float, default=0.3)
    parser.add_argument("--mask-match-iou-thresh", type=float, default=0.1)
    parser.add_argument(
        "--missing-mask-policy",
        choices=("skip_person", "error"),
        default="skip_person",
    )
    parser.add_argument(
        "--background-fill",
        choices=("median", "black", "blur"),
        default="median",
    )
    parser.add_argument("--background-mask-dilate", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser


def normalize_optional_subdir(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    if not normalized:
        return None
    if normalized.lower() in {"none", "null"}:
        return None
    return normalized


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.image_subdir = normalize_optional_subdir(args.image_subdir)
    args.annotation_subdir = normalize_optional_subdir(args.annotation_subdir)
    if args.max_images_per_split is not None and args.max_images_per_split < 1:
        parser.error("--max-images-per-split must be >= 1 when provided")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be in [1, 100]")
    if args.background_mask_dilate < 0:
        parser.error("--background-mask-dilate must be >= 0")
    return args


def manifest_path(output_root: Path) -> Path:
    return output_root / "manifest.json"


def load_manifest(output_root: Path) -> dict[str, Any]:
    path = manifest_path(output_root)
    if not path.exists():
        return {
            "output_root": str(output_root),
            "pipeline_version": PIPELINE_VERSION,
            "source_dataset": "person_in_context_sample",
            "source_root": None,
            "segmentation_mask_pipeline_version": SEGMENTATION_MASK_PIPELINE_VERSION,
            "camera_pipeline_version": CAMERA_PIPELINE_VERSION,
            "background_pipeline_version": BACKGROUND_PIPELINE_VERSION,
            "training_ready_background": False,
            "updated_at": utc_now_iso(),
            "videos": [],
        }
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Manifest must be a JSON object: {path}")
    payload.setdefault("videos", [])
    return payload


def update_manifest(output_root: Path, *, input_root: Path, video_meta: dict[str, Any]) -> None:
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
    manifest.update(
        {
            "output_root": str(output_root),
            "pipeline_version": PIPELINE_VERSION,
            "source_dataset": "person_in_context_sample",
            "source_root": str(input_root),
            "segmentation_mask_pipeline_version": SEGMENTATION_MASK_PIPELINE_VERSION,
            "camera_pipeline_version": CAMERA_PIPELINE_VERSION,
            "background_pipeline_version": BACKGROUND_PIPELINE_VERSION,
            "training_ready_background": False,
            "updated_at": utc_now_iso(),
            "videos": videos,
        }
    )
    atomic_write_json(manifest_path(output_root), manifest)


def output_video_dir(output_root: Path, sequence_id: str, video_id: str) -> Path:
    return output_root / sequence_id / video_id


def write_video_meta(video_dir: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(video_dir / "video_meta.json", payload)


def segmentation_masks_path(frame_dir: Path) -> Path:
    return frame_dir / "segmentation_masks.npz"


def is_frame_complete_for_pic(writer: PoseImageFrameWriter, video_dir: Path, frame_index: int) -> bool:
    if not writer.is_frame_complete(video_dir, frame_index, require_depth=False):
        return False
    return segmentation_masks_path(writer.frame_dir(video_dir, frame_index)).exists()


def build_video_meta(source: Any, *, kept_frames: int) -> dict[str, Any]:
    return {
        "sequence_id": source.sequence_id,
        "video_id": source.video_id,
        "split": source.split,
        "video_uri": str(source.image_path),
        "annotation_uri": None if source.annotation_path is None else str(source.annotation_path),
        "fps": 1.0,
        "resolution": [int(source.image_size[0]), int(source.image_size[1])],
        "total_frames": 1,
        "background_frame_index": None,
        "inference_start_frame_index": 1,
        "inference_frames_considered": 1,
        "kept_frames": int(kept_frames),
        "skipped_frames": int(1 - kept_frames),
        "pipeline_version": PIPELINE_VERSION,
        "segmentation_mask_pipeline_version": SEGMENTATION_MASK_PIPELINE_VERSION,
        "camera_pipeline_version": CAMERA_PIPELINE_VERSION,
        "background_pipeline_version": BACKGROUND_PIPELINE_VERSION,
        "background_source": "mask_fill_placeholder",
        "background_is_object_removal": False,
        "training_ready_background": False,
        "background_warning": BACKGROUND_WARNING,
        "updated_at": utc_now_iso(),
    }


def process_source(
    *,
    source: Any,
    output_root: Path,
    writer: PoseImageFrameWriter,
    detector: SAM3DBodyWrapper,
    bbox_thresh: float,
    nms_thresh: float,
    background_fill: str,
    background_mask_dilate: int,
) -> dict[str, Any] | None:
    video_dir = output_video_dir(output_root, source.sequence_id, source.video_id)
    frame_dir = writer.frame_dir(video_dir, 1)
    logger = JsonlLogger(output_root / "_logs" / f"{source.video_id}.jsonl")
    logger.write(
        "image_started",
        sequence_id=source.sequence_id,
        split=source.split,
        video_id=source.video_id,
        video_uri=str(source.image_path),
        annotation_uri=None if source.annotation_path is None else str(source.annotation_path),
    )

    if is_frame_complete_for_pic(writer, video_dir, 1) and not writer.config.overwrite:
        logger.write(
            "image_skipped_existing",
            sequence_id=source.sequence_id,
            split=source.split,
            video_id=source.video_id,
            frame_index=1,
        )
        video_meta = build_video_meta(source, kept_frames=1)
        write_video_meta(video_dir, video_meta)
        return video_meta

    try:
        frame_rgb = np.asarray(_load_rgb_image_allow_truncated(source.image_path), dtype=np.uint8)

        intrinsic = detector.estimate_intrinsic(frame_rgb)
        detections = detector.process_image(
            frame_rgb,
            intrinsic=intrinsic,
            bbox_thr=bbox_thresh,
            nms_thr=nms_thresh,
            use_mask=True,
        )
        if not detections:
            logger.write(
                "image_skipped_no_detections",
                sequence_id=source.sequence_id,
                split=source.split,
                video_id=source.video_id,
                frame_index=1,
            )
            return None

        pose_arrays = detector.stack_pose_arrays(detections)
        detection_record = detector.build_detection_record(
            detections,
            frame_index=1,
            video_uri=str(source.image_path),
        )
        camera_block = detector.build_camera_block(
            detections,
            image_size=source.image_size,
            intrinsic=intrinsic,
            source="moge2_estimated_intrinsic",
        )
        mask_bundle = detector.stack_masks(detections, image_size=source.image_size)
        background_rgb = build_mask_fill_background(
            frame_rgb,
            mask_bundle["masks"],
            fill=background_fill,
            dilate_pixels=background_mask_dilate,
        )

        writer.write_background(video_dir, background_rgb)
        write_result = writer.write_frame(
            video_dir,
            1,
            frame_rgb,
            pose_arrays,
            detection_record,
            camera_block,
        )
        writer.write_segmentation_masks(
            write_result.frame_dir,
            masks=mask_bundle["masks"],
            boxes_xyxy=mask_bundle["boxes_xyxy"],
            scores=mask_bundle["scores"],
            source="sam3_matched_to_vitdet_v1",
        )
        video_meta = build_video_meta(source, kept_frames=1)
        write_video_meta(video_dir, video_meta)
        validation_summary = validate_video_dir(video_dir)
        logger.write(
            "image_validated",
            sequence_id=source.sequence_id,
            split=source.split,
            video_id=source.video_id,
            checked_frames=validation_summary["checked_frames"],
        )
        logger.write(
            "image_finished",
            sequence_id=source.sequence_id,
            split=source.split,
            video_id=source.video_id,
            frame_index=1,
            num_persons=int(detection_record["num_persons"]),
        )
        return video_meta
    except Exception as exc:
        logger.write(
            "image_failed",
            sequence_id=source.sequence_id,
            split=source.split,
            video_id=source.video_id,
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        raise


def run(args: argparse.Namespace) -> int:
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    dataset = PersonInContextDataset(
        root=input_root,
        splits=tuple(split.strip() for split in args.splits.split(",") if split.strip()),
        image_glob=args.image_glob,
        sequence_id=args.sequence_id,
        max_images_per_split=args.max_images_per_split,
        image_subdir=args.image_subdir,
        annotation_subdir=args.annotation_subdir,
    )
    writer = PoseImageFrameWriter(
        output_root,
        config=WriterConfig(
            jpeg_quality=args.jpeg_quality,
            overwrite=args.overwrite,
            render_depth=False,
        ),
    )
    detector = SAM3DBodyWrapper(
        checkpoint_root=args.checkpoint_root,
        repo_root=REPO_ROOT,
        device=args.device,
        bbox_thr=args.bbox_thresh,
        nms_thr=args.nms_thresh,
        use_mask=True,
        segmentor_name="sam3",
        segmentor_path=args.sam3_checkpoint,
        mask_match_iou_thresh=args.mask_match_iou_thresh,
        missing_mask_policy=args.missing_mask_policy,
        use_fov_estimator=True,
        fov_estimator_name="moge2",
        fov_estimator_path=args.moge_path,
        require_estimated_intrinsic=True,
    )

    sources = list(dataset.iter_sources())
    if not sources:
        raise FileNotFoundError(
            f"No images found for --image-glob {args.image_glob!r} under {input_root}"
        )

    progress = tqdm(sources, total=len(sources), desc="person_in_context", unit="image")
    for source in progress:
        video_meta = process_source(
            source=source,
            output_root=output_root,
            writer=writer,
            detector=detector,
            bbox_thresh=args.bbox_thresh,
            nms_thresh=args.nms_thresh,
            background_fill=args.background_fill,
            background_mask_dilate=args.background_mask_dilate,
        )
        if video_meta is not None:
            update_manifest(output_root, input_root=input_root, video_meta=video_meta)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
