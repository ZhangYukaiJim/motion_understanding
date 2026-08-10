from __future__ import annotations

import argparse
import json
import sys
import traceback
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):  # type: ignore[no-redef]
        return iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
if str(PREPROCESSING_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_SRC_ROOT))

from preprocessing.datasets.egoexo4d_local import (  # noqa: E402
    DEFAULT_CAMERAS,
    EgoExo4DLocalDataset,
    evenly_spaced_frame_indices,
)
from preprocessing.detectors.sam3d_body import SAM3DBodyWrapper  # noqa: E402
from preprocessing.pipeline.background import build_mask_fill_background  # noqa: E402
from preprocessing.pipeline.pose_image_writer import PoseImageFrameWriter, WriterConfig  # noqa: E402
from preprocessing.rendering import DepthRenderConfig, MeshDepthRenderer, extract_mhr_faces  # noqa: E402
from preprocess_video_dataset import (  # noqa: E402
    DEPTH_PIPELINE_VERSION,
    JsonlLogger,
    atomic_write_json,
    build_world_vertices,
    utc_now_iso,
)
from validate_pose_image_dataset import validate_video_dir  # noqa: E402


PIPELINE_VERSION = "egoexo4d_dynamic_mini_v1"
RAW_MASK_PIPELINE_VERSION = "raw_sam3_masks_v1"
BACKGROUND_PIPELINE_VERSION = "raw_sam3_union_black_fill_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare the local Ego-Exo4D dynamic-background mini dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/preprocessing/egoexo4d_cam01_cam04_dynamic_mini_v1.yaml",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-takes", type=int, default=None)
    parser.add_argument("--take", action="append", default=None, help="Optional take allowlist; repeat as needed.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--rebuild-manifest-only", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("--shard-index must be in [0, --shard-count)")
    if args.max_takes is not None and args.max_takes < 1:
        raise ValueError("--max-takes must be positive")
    return args


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Preprocessing config must be a mapping: {path}")
    return payload


def read_selected_frames(video_path: Path, frame_indices: tuple[int, ...]) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    frames: dict[int, np.ndarray] = {}
    try:
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                raise IndexError(f"Unable to decode frame {frame_index} from {video_path}")
            frames[frame_index] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    return frames


def frame_is_complete(frame_dir: Path) -> bool:
    required = (
        "frame.jpg",
        "background.jpg",
        "mhr_pose.npz",
        "camera.json",
        "detections.json",
        "raw_sam3_masks.npz",
        "depth.npz",
    )
    return all((frame_dir / name).is_file() for name in required) and not (frame_dir / "background.jpg").is_symlink()


def process_source(
    source,
    *,
    output_root: Path,
    writer: PoseImageFrameWriter,
    detector: SAM3DBodyWrapper,
    faces: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    video_dir = output_root / source.sequence_id / source.video_id
    video_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(output_root / "_logs" / f"{source.sequence_id}__{source.video_id}.jsonl")
    frame_indices = evenly_spaced_frame_indices(source.metadata.frame_count, int(config["samples_per_camera"]))
    frames = read_selected_frames(source.video_path, frame_indices)
    kept = 0
    skipped_no_mask = 0
    skipped_no_pose = 0
    skipped_failed = 0
    for frame_index in tqdm(frame_indices, desc=f"{source.take_id}/{source.video_id}", unit="frame"):
        frame_dir = writer.frame_dir(video_dir, frame_index)
        if frame_is_complete(frame_dir) and not writer.config.overwrite:
            kept += 1
            continue
        frame_rgb = frames[frame_index]
        try:
            raw_masks = detector.predict_person_masks(frame_rgb)
            if raw_masks["masks"].shape[0] == 0:
                skipped_no_mask += 1
                logger.write("frame_skipped_no_raw_masks", frame_index=frame_index)
                continue
            background = build_mask_fill_background(
                frame_rgb,
                raw_masks["masks"],
                fill=str(config["background_fill"]),
                dilate_pixels=int(config["background_dilation_pixels"]),
            )
            detections = detector.process_image(
                frame_rgb,
                bbox_thr=float(config["bbox_threshold"]),
                nms_thr=float(config["nms_threshold"]),
                use_mask=False,
            )
            if not detections:
                skipped_no_pose += 1
                logger.write("frame_skipped_no_pose", frame_index=frame_index)
                continue
            pose_arrays = detector.stack_pose_arrays(detections)
            detection_record = detector.build_detection_record(
                detections,
                frame_index=frame_index,
                video_uri=str(source.video_path),
            )
            camera_block = detector.build_camera_block(
                detections,
                image_size=source.metadata.image_size,
                source="sam3d_body_predicted_intrinsic",
            )
            write_result = writer.write_frame(
                video_dir,
                frame_index,
                frame_rgb,
                pose_arrays,
                detection_record,
                camera_block,
                background_rgb=background,
            )
            writer.write_raw_person_masks(
                write_result.frame_dir,
                masks=raw_masks["masks"],
                union_mask=raw_masks["union_mask"],
                boxes_xyxy=raw_masks["boxes_xyxy"],
                scores=raw_masks["scores"],
                score_threshold=float(config["sam3_score_threshold"]),
            )
            intrinsic = np.asarray(camera_block["intrinsic"], dtype=np.float32)
            renderer = MeshDepthRenderer(
                faces=faces,
                image_size=source.metadata.image_size,
                intrinsic=intrinsic,
                config=DepthRenderConfig(
                    znear=float(config["depth_znear"]),
                    zfar=float(config["depth_zfar"]),
                ),
            )
            try:
                depth, depth_mask = renderer.render(build_world_vertices(pose_arrays))
            finally:
                renderer.close()
            writer.write_depth(
                write_result.frame_dir,
                depth,
                depth_mask,
                expected_resolution=source.metadata.image_size,
            )
            kept += 1
            logger.write(
                "frame_written",
                frame_index=frame_index,
                num_raw_masks=int(raw_masks["masks"].shape[0]),
                num_pose_persons=len(detections),
            )
        except Exception as exc:
            skipped_failed += 1
            shutil.rmtree(frame_dir, ignore_errors=True)
            logger.write(
                "frame_failed",
                frame_index=frame_index,
                error_type=type(exc).__name__,
                error=str(exc),
                traceback=traceback.format_exc(),
            )

    considered = len(frame_indices)
    video_meta = {
        "sequence_id": source.sequence_id,
        "take_id": source.take_id,
        "video_id": source.video_id,
        "camera_id": source.video_id,
        "split": source.split,
        "video_uri": str(source.video_path),
        "fps": float(source.metadata.fps),
        "resolution": [source.metadata.width, source.metadata.height],
        "total_frames": int(source.metadata.frame_count),
        "background_frame_index": None,
        "background_scope": "frame",
        "background_filename": "background.jpg",
        "background_source": "raw_sam3_person_union_black_fill",
        "background_is_object_removal": False,
        "training_ready_background": True,
        "background_mask_dilation_pixels": int(config["background_dilation_pixels"]),
        "sampled_source_frame_indices": list(frame_indices),
        "samples_per_camera": int(config["samples_per_camera"]),
        "inference_start_frame_index": 0,
        "inference_frames_considered": considered,
        "kept_frames": kept,
        "skipped_frames": considered - kept,
        "skipped_no_mask_frames": skipped_no_mask,
        "skipped_no_pose_frames": skipped_no_pose,
        "skipped_failed_frames": skipped_failed,
        "raw_sam3_mask_pipeline_version": RAW_MASK_PIPELINE_VERSION,
        "background_pipeline_version": BACKGROUND_PIPELINE_VERSION,
        "depth_pipeline_version": DEPTH_PIPELINE_VERSION if kept > 0 else None,
        "depth_frames": kept,
        "pipeline_version": PIPELINE_VERSION,
        "updated_at": utc_now_iso(),
    }
    atomic_write_json(video_dir / "video_meta.json", video_meta)
    if kept > 0:
        validate_video_dir(video_dir)
    return video_meta


def rebuild_manifest(output_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    videos = []
    for meta_path in sorted(output_root.glob("*/cam0[1-4]/video_meta.json")):
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if payload.get("pipeline_version") == PIPELINE_VERSION:
            videos.append(payload)
    teacher_models = sorted(
        {
            model
            for video in videos
            for model in (video.get("teacher_embedding_models", []) or [])
        }
    )
    reference_models = sorted(
        {
            model
            for video in videos
            for model in (video.get("reference_caption_models", []) or [])
        }
    )
    manifest = {
        "output_root": str(output_root),
        "source_dataset": "egoexo4d_local_downscaled_448",
        "dataset_version": config["dataset_version"],
        "source_root": str(Path(config["input_root"]).expanduser().resolve()),
        "camera_ids": list(config["cameras"]),
        "require_all_cameras": bool(config["require_all_cameras"]),
        "split_unit": "take",
        "split_strategy": "sha256_take",
        "split_seed": int(config["split_seed"]),
        "split_ratios": {
            "train": float(config["train_ratio"]),
            "val": float(config["val_ratio"]),
            "test": 1.0 - float(config["train_ratio"]) - float(config["val_ratio"]),
        },
        "samples_per_camera": int(config["samples_per_camera"]),
        "background_scope": "frame",
        "background_mask_dilation_pixels": int(config["background_dilation_pixels"]),
        "prompt": str(config["prompt"]),
        "pipeline_version": PIPELINE_VERSION,
        "depth_pipeline_version": DEPTH_PIPELINE_VERSION,
        "updated_at": utc_now_iso(),
        "videos": sorted(videos, key=lambda item: (item["sequence_id"], item["video_id"])),
    }
    if teacher_models:
        manifest["teacher_embedding_models"] = teacher_models
        manifest["teacher_embedding_pipeline_version"] = (
            "teacher_embedding_v1"
            if all(video.get("teacher_embedding_pipeline_version") == "teacher_embedding_v1" for video in videos)
            else None
        )
    if reference_models:
        manifest["reference_caption_models"] = reference_models
        manifest["reference_caption_pipeline_version"] = (
            "reference_caption_v1"
            if all(
                video.get("split") != "test"
                or video.get("reference_caption_pipeline_version") == "reference_caption_v1"
                for video in videos
            )
            else None
        )
    atomic_write_json(output_root / "manifest.json", manifest)
    return manifest


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    output_root = Path(config["output_root"]).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if args.rebuild_manifest_only:
        manifest = rebuild_manifest(output_root, config)
        print(json.dumps({"manifest_videos": len(manifest["videos"]), "output_root": str(output_root)}, indent=2))
        return 0

    dataset = EgoExo4DLocalDataset(
        config["input_root"],
        cameras=tuple(config.get("cameras", DEFAULT_CAMERAS)),
        video_subdir=str(config["video_subdir"]),
        require_all_cameras=bool(config["require_all_cameras"]),
        split_seed=int(config["split_seed"]),
        train_ratio=float(config["train_ratio"]),
        val_ratio=float(config["val_ratio"]),
        take_allowlist=set(args.take) if args.take else None,
        max_takes=args.max_takes,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
    )
    writer = PoseImageFrameWriter(
        output_root,
        WriterConfig(
            jpeg_quality=int(config["jpeg_quality"]),
            overwrite=args.overwrite,
            render_depth=True,
            background_scope="frame",
        ),
    )
    detector = SAM3DBodyWrapper(
        config["checkpoint_root"],
        repo_root=REPO_ROOT,
        device=args.device,
        bbox_thr=float(config["bbox_threshold"]),
        nms_thr=float(config["nms_threshold"]),
        use_mask=True,
        segmentor_name="sam3",
        segmentor_path=config["sam3_checkpoint"],
        segmentor_score_threshold=float(config["sam3_score_threshold"]),
    )
    faces = extract_mhr_faces(detector._load_estimator())
    processed = 0
    kept_frames = 0
    for source in dataset.iter_sources():
        meta = process_source(
            source,
            output_root=output_root,
            writer=writer,
            detector=detector,
            faces=faces,
            config=config,
        )
        processed += 1
        kept_frames += int(meta["kept_frames"])
    print(
        json.dumps(
            {
                "processed_videos": processed,
                "kept_frames": kept_frames,
                "shard_index": args.shard_index,
                "shard_count": args.shard_count,
                "output_root": str(output_root),
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
