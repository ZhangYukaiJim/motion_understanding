from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
for candidate in (SRC_ROOT, PREPROCESSING_SRC_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from motion_understanding.data.teacher_embeddings import TEACHER_EMBEDDING_SCHEMA_VERSION  # noqa: E402
from motion_understanding.data.datasets.pose_image_dataset import validate_background_filename  # noqa: E402

from preprocessing.pipeline.frame_record import (  # noqa: E402
    DEPTH_ARRAY_KEY,
    DEPTH_MASK_KEY,
    EXPECTED_FRAME_FILES,
    EXPECTED_FRAME_FILES_WITH_DEPTH,
    REFERENCE_CAPTIONS_FILE,
    REQUIRED_POSE_KEYS,
    build_camera_block,
    build_detection_record,
    validate_camera_block,
    validate_depth_arrays,
    validate_pose_arrays,
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def read_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.load()
        return image.size


def validate_frame_dir(
    frame_dir: Path,
    expected_resolution: tuple[int, int],
    *,
    require_depth: bool = False,
    require_segmentation_masks: bool = False,
    require_reference_captions: bool = False,
    require_teacher_embeddings: bool = False,
    teacher_embedding_models: list[str] | None = None,
    background_filename: str = "background.jpg",
    video_dir: Path | None = None,
    background_scope: str = "video",
    require_raw_sam3_masks: bool = False,
) -> dict[str, Any]:
    background_filename = validate_background_filename(background_filename)
    expected_files = EXPECTED_FRAME_FILES_WITH_DEPTH if require_depth else EXPECTED_FRAME_FILES
    for name in expected_files:
        artifact_path = frame_dir / name
        if not artifact_path.exists() and not artifact_path.is_symlink():
            raise FileNotFoundError(f"Missing frame artifact: {artifact_path}")
    if require_reference_captions:
        reference_path = frame_dir / REFERENCE_CAPTIONS_FILE
        if not reference_path.exists():
            raise FileNotFoundError(f"Missing frame artifact: {reference_path}")
        reference_payload = load_json(reference_path)
        if reference_payload.get("schema_version") != "reference_captions_v1":
            raise ValueError(f"Unexpected reference caption schema in {reference_path}: {reference_payload.get('schema_version')!r}")
        references = reference_payload.get("references")
        if not isinstance(references, dict) or not references:
            raise ValueError(f"reference_captions.json must contain a non-empty references mapping: {reference_path}")

    if require_teacher_embeddings:
        models = teacher_embedding_models or []
        if not models:
            raise ValueError("teacher_embedding_pipeline_version is set but teacher_embedding_models is empty")
        embedding_dir = frame_dir / "precomputed_teacher_embedding"
        if not embedding_dir.exists():
            raise FileNotFoundError(f"Missing frame artifact: {embedding_dir}")
        for model_key in models:
            validate_teacher_embedding_file(embedding_dir / f"{model_key}.npz")

    selected_background_path = resolve_background_path(
        frame_dir=frame_dir,
        video_dir=video_dir or frame_dir.parent.parent,
        background_filename=background_filename,
    )
    if background_filename == "background.jpg" and background_scope == "video":
        background_link = frame_dir / "background.jpg"
        if not background_link.is_symlink():
            raise ValueError(f"Frame background link is not a symlink: {background_link}")
        link_target = os.readlink(background_link)
        if os.path.isabs(link_target):
            raise ValueError(f"Frame background symlink must be relative: {background_link} -> {link_target}")
        resolved_background = background_link.resolve(strict=True)
        if resolved_background.name != "background.jpg":
            raise ValueError(f"Unexpected background symlink target for {background_link}: {resolved_background}")
    elif background_filename == "background.jpg" and background_scope == "frame":
        background_file = frame_dir / "background.jpg"
        if background_file.is_symlink() or not background_file.is_file():
            raise ValueError(f"Frame-local background must be a regular file: {background_file}")
    elif background_scope not in {"video", "frame"}:
        raise ValueError(f"Unsupported background_scope: {background_scope!r}")

    frame_path = frame_dir / "frame.jpg"
    frame_size = read_image_size(frame_path)
    if frame_size != expected_resolution:
        raise ValueError(
            f"Frame resolution mismatch for {frame_path}: {frame_size} != {expected_resolution}"
        )
    background_size = read_image_size(selected_background_path)
    if background_size != expected_resolution:
        raise ValueError(
            f"Background resolution mismatch for {selected_background_path}: {background_size} != {expected_resolution}"
        )

    camera_payload = load_json(frame_dir / "camera.json")
    camera_block = build_camera_block(camera_payload)
    validate_camera_block(camera_block)
    if tuple(camera_block.image_size) != expected_resolution:
        raise ValueError(
            f"camera.json image_size mismatch for {frame_dir}: {camera_block.image_size} != {expected_resolution}"
        )

    detections_payload = load_json(frame_dir / "detections.json")
    detection_record = build_detection_record(detections_payload)
    expected_frame_index = int(frame_dir.name)
    if detection_record.frame_index != expected_frame_index:
        raise ValueError(
            f"detections.json frame_index mismatch for {frame_dir}: {detection_record.frame_index} != {expected_frame_index}"
        )
    if detection_record.num_persons < 1:
        raise ValueError(f"detections.json must contain at least one person for kept frame {frame_dir}")

    pose_path = frame_dir / "mhr_pose.npz"
    with np.load(pose_path, allow_pickle=False) as pose_npz:
        pose_arrays = {key: pose_npz[key] for key in pose_npz.files}
    missing_pose_keys = sorted(set(REQUIRED_POSE_KEYS).difference(pose_arrays))
    if missing_pose_keys:
        raise KeyError(f"Missing required pose keys in {pose_path}: {missing_pose_keys}")
    validated_pose = validate_pose_arrays(pose_arrays, expected_persons=detection_record.num_persons)
    for key in REQUIRED_POSE_KEYS:
        if key not in validated_pose:
            raise KeyError(f"Required validated pose key missing after validation: {key}")

    if require_depth:
        depth_path = frame_dir / "depth.npz"
        with np.load(depth_path, allow_pickle=False) as depth_npz:
            if DEPTH_ARRAY_KEY not in depth_npz.files or DEPTH_MASK_KEY not in depth_npz.files:
                raise KeyError(
                    f"depth.npz must contain {DEPTH_ARRAY_KEY!r} and {DEPTH_MASK_KEY!r}: {depth_path}"
                )
            depth = depth_npz[DEPTH_ARRAY_KEY]
            mask = depth_npz[DEPTH_MASK_KEY]
        validate_depth_arrays(depth, mask, expected_resolution)

    if require_segmentation_masks:
        segmentation_path = frame_dir / "segmentation_masks.npz"
        if not segmentation_path.exists():
            raise FileNotFoundError(f"Missing frame artifact: {segmentation_path}")
        with np.load(segmentation_path, allow_pickle=False) as segmentation_npz:
            required = {"masks", "boxes_xyxy", "scores", "schema_version"}
            missing = sorted(required.difference(segmentation_npz.files))
            if missing:
                raise KeyError(
                    f"segmentation_masks.npz missing required keys in {segmentation_path}: {missing}"
                )
            masks = segmentation_npz["masks"]
            boxes_xyxy = segmentation_npz["boxes_xyxy"]
            scores = segmentation_npz["scores"]
            schema_version = str(segmentation_npz["schema_version"])
        if schema_version != "segmentation_masks_v1":
            raise ValueError(
                f"Unexpected segmentation mask schema in {segmentation_path}: {schema_version!r}"
            )
        if masks.ndim != 3:
            raise ValueError(f"segmentation masks must have rank 3 in {segmentation_path}, got {masks.shape}")
        expected_mask_shape = (expected_resolution[1], expected_resolution[0])
        if masks.shape[0] != detection_record.num_persons:
            raise ValueError(
                f"segmentation mask person count mismatch for {segmentation_path}: {masks.shape[0]} != {detection_record.num_persons}"
            )
        if masks.shape[1:] != expected_mask_shape:
            raise ValueError(
                f"segmentation mask resolution mismatch for {segmentation_path}: {masks.shape[1:]} != {expected_mask_shape}"
            )
        if masks.dtype not in (np.uint8, np.bool_):
            raise ValueError(
                f"segmentation masks must be uint8 or bool in {segmentation_path}, got {masks.dtype}"
            )
        unique_mask_values = np.unique(masks.astype(np.uint8, copy=False))
        if np.setdiff1d(unique_mask_values, np.array([0, 1], dtype=np.uint8)).size > 0:
            raise ValueError(
                f"segmentation masks must be binary in {segmentation_path}, got values {unique_mask_values.tolist()}"
            )
        if boxes_xyxy.shape != (detection_record.num_persons, 4):
            raise ValueError(
                f"segmentation mask boxes shape mismatch for {segmentation_path}: {boxes_xyxy.shape} != {(detection_record.num_persons, 4)}"
            )
        if np.asarray(scores).shape != (detection_record.num_persons,):
            raise ValueError(
                f"segmentation mask scores shape mismatch for {segmentation_path}: {np.asarray(scores).shape} != {(detection_record.num_persons,)}"
            )

    if require_raw_sam3_masks:
        validate_raw_sam3_masks(frame_dir / "raw_sam3_masks.npz", expected_resolution)

    return {
        "frame_index": expected_frame_index,
        "num_persons": detection_record.num_persons,
        "background_path": str(selected_background_path),
    }


def resolve_background_path(*, frame_dir: Path, video_dir: Path, background_filename: str) -> Path:
    background_filename = validate_background_filename(background_filename)
    for candidate in (frame_dir / background_filename, video_dir / background_filename):
        if candidate.exists() and candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing background image {background_filename!r} for frame directory: {frame_dir}")


def validate_video_dir(video_dir: Path, *, background_filename: str = "background.jpg") -> dict[str, Any]:
    background_filename = validate_background_filename(background_filename)
    video_dir = video_dir.expanduser().resolve()
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")

    video_meta_path = video_dir / "video_meta.json"
    if not video_meta_path.exists():
        raise FileNotFoundError(f"Missing video_meta.json: {video_meta_path}")
    video_meta = load_json(video_meta_path)
    background_scope = str(video_meta.get("background_scope", "video"))

    resolution = tuple(int(value) for value in video_meta["resolution"])
    if len(resolution) != 2:
        raise ValueError(f"Invalid resolution in {video_meta_path}: {video_meta.get('resolution')}")

    background_path = video_dir / background_filename
    if background_path.exists():
        background_size = read_image_size(background_path)
        if background_size != resolution:
            raise ValueError(
                f"Background resolution mismatch for {background_path}: {background_size} != {resolution}"
            )

    require_depth = video_meta.get("depth_pipeline_version") is not None
    require_segmentation_masks = video_meta.get("segmentation_mask_pipeline_version") is not None
    require_reference_captions = video_meta.get("reference_caption_pipeline_version") is not None
    require_teacher_embeddings = video_meta.get("teacher_embedding_pipeline_version") is not None
    require_raw_sam3_masks = video_meta.get("raw_sam3_mask_pipeline_version") is not None
    teacher_embedding_models = list(video_meta.get("teacher_embedding_models", []) or [])
    frames_dir = video_dir / "frames"
    frame_dirs = []
    if frames_dir.exists():
        frame_dirs = sorted(path for path in frames_dir.iterdir() if path.is_dir())

    checked_frames = 0
    selected_background_paths: list[str] = []
    for frame_dir in frame_dirs:
        frame_summary = validate_frame_dir(
            frame_dir,
            resolution,
            require_depth=require_depth,
            require_segmentation_masks=require_segmentation_masks,
            require_reference_captions=require_reference_captions,
            require_teacher_embeddings=require_teacher_embeddings,
            teacher_embedding_models=teacher_embedding_models,
            background_filename=background_filename,
            video_dir=video_dir,
            background_scope=background_scope,
            require_raw_sam3_masks=require_raw_sam3_masks,
        )
        selected_background_paths.append(str(frame_summary["background_path"]))
        checked_frames += 1

    kept_frames = int(video_meta["kept_frames"])
    if checked_frames != kept_frames:
        raise ValueError(
            f"kept_frames mismatch for {video_dir}: video_meta={kept_frames}, on_disk={checked_frames}"
        )

    inference_frames_considered = int(video_meta.get("inference_frames_considered", kept_frames))
    skipped_frames = int(video_meta["skipped_frames"])
    if inference_frames_considered - kept_frames != skipped_frames:
        raise ValueError(
            f"skipped_frames mismatch for {video_dir}: expected {inference_frames_considered - kept_frames}, got {skipped_frames}"
        )

    background_frame_index = video_meta.get("background_frame_index")
    minimum_total_frames = kept_frames + (1 if background_frame_index is not None else 0)
    if int(video_meta["total_frames"]) < minimum_total_frames:
        raise ValueError(
            f"total_frames is too small for {video_dir}: {video_meta['total_frames']} < {minimum_total_frames}"
        )

    if require_depth:
        depth_frames = int(video_meta.get("depth_frames", checked_frames))
        on_disk_depth_frames = 0
        for frame_dir in frame_dirs:
            if (frame_dir / "depth.npz").exists():
                on_disk_depth_frames += 1
        if depth_frames != on_disk_depth_frames:
            raise ValueError(
                f"depth_frames mismatch for {video_dir}: video_meta={depth_frames}, on_disk={on_disk_depth_frames}"
            )

    if require_reference_captions:
        reference_caption_frames = int(video_meta.get("reference_caption_frames", checked_frames))
        on_disk_reference_caption_frames = 0
        for frame_dir in frame_dirs:
            if (frame_dir / REFERENCE_CAPTIONS_FILE).exists():
                on_disk_reference_caption_frames += 1
        if reference_caption_frames != on_disk_reference_caption_frames:
            raise ValueError(
                f"reference_caption_frames mismatch for {video_dir}: video_meta={reference_caption_frames}, on_disk={on_disk_reference_caption_frames}"
            )

    if require_teacher_embeddings:
        teacher_embedding_frames = int(video_meta.get("teacher_embedding_frames", checked_frames))
        on_disk_teacher_embedding_frames = 0
        for frame_dir in frame_dirs:
            if all((frame_dir / "precomputed_teacher_embedding" / f"{model_key}.npz").exists() for model_key in teacher_embedding_models):
                on_disk_teacher_embedding_frames += 1
        if teacher_embedding_frames != on_disk_teacher_embedding_frames:
            raise ValueError(
                f"teacher_embedding_frames mismatch for {video_dir}: video_meta={teacher_embedding_frames}, on_disk={on_disk_teacher_embedding_frames}"
            )

    return {
        "sequence_id": video_meta.get("sequence_id", video_dir.parent.name),
        "video_id": video_meta.get("video_id", video_dir.name),
        "checked_frames": checked_frames,
        "background_path": selected_background_paths[0] if selected_background_paths else str(background_path),
        "background_filename": background_filename,
        "background_scope": background_scope,
    }


def validate_raw_sam3_masks(path: Path, expected_resolution: tuple[int, int]) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing raw SAM3 masks: {path}")
    with np.load(path, allow_pickle=False) as payload:
        required = {
            "masks",
            "union_mask",
            "boxes_xyxy",
            "scores",
            "prompt",
            "score_threshold",
            "source",
            "schema_version",
        }
        missing = sorted(required.difference(payload.files))
        if missing:
            raise KeyError(f"raw_sam3_masks.npz missing required keys in {path}: {missing}")
        masks = np.asarray(payload["masks"])
        union_mask = np.asarray(payload["union_mask"])
        boxes = np.asarray(payload["boxes_xyxy"])
        scores = np.asarray(payload["scores"])
        schema_version = str(payload["schema_version"])
    expected_shape = (expected_resolution[1], expected_resolution[0])
    if schema_version != "raw_sam3_masks_v1":
        raise ValueError(f"Unexpected raw SAM3 mask schema in {path}: {schema_version!r}")
    if masks.ndim != 3 or masks.shape[0] < 1 or masks.shape[1:] != expected_shape:
        raise ValueError(f"Invalid raw SAM3 mask shape in {path}: {masks.shape}")
    if union_mask.shape != expected_shape:
        raise ValueError(f"Invalid raw SAM3 union shape in {path}: {union_mask.shape}")
    if boxes.shape != (masks.shape[0], 4) or scores.shape != (masks.shape[0],):
        raise ValueError(f"Raw SAM3 mask metadata count mismatch in {path}")
    if not np.array_equal((union_mask > 0).astype(np.uint8), np.any(masks > 0, axis=0).astype(np.uint8)):
        raise ValueError(f"Raw SAM3 union does not match masks in {path}")


def validate_teacher_embedding_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing teacher embedding artifact: {path}")
    with np.load(path, allow_pickle=False) as payload:
        required = {"tokens", "teacher_name", "pretrained_model_name", "image_size", "num_tokens", "token_dim", "source_image", "schema_version"}
        missing = sorted(required.difference(payload.files))
        if missing:
            raise KeyError(f"Teacher embedding metadata missing keys in {path}: {missing}")
        tokens = payload["tokens"]
        if tokens.ndim != 2:
            raise ValueError(f"Teacher embedding tokens must be rank 2 in {path}, got shape {tokens.shape}")
        schema_version = str(payload["schema_version"])
        if schema_version != TEACHER_EMBEDDING_SCHEMA_VERSION:
            raise ValueError(f"Unexpected teacher embedding schema in {path}: {schema_version!r}")


def iter_video_dirs(output_root: Path, sequence_id: str | None, video_id: str | None):
    if video_id is not None:
        if sequence_id is None:
            raise ValueError("--video-id requires --sequence-id")
        yield (output_root / sequence_id / video_id).resolve()
        return

    if sequence_id is not None:
        sequence_dir = (output_root / sequence_id).resolve()
        if not sequence_dir.exists():
            raise FileNotFoundError(f"Sequence directory not found: {sequence_dir}")
        for child in sorted(sequence_dir.iterdir()):
            if child.is_dir() and (child / "video_meta.json").exists():
                yield child
        return

    for sequence_dir in sorted(path for path in output_root.iterdir() if path.is_dir()):
        if sequence_dir.name.startswith("_"):
            continue
        for child in sorted(sequence_dir.iterdir()):
            if child.is_dir() and (child / "video_meta.json").exists():
                yield child


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate pose-image dataset outputs produced by preprocessing scripts.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Dataset output root containing manifest.json and sequence directories.",
    )
    parser.add_argument("--sequence-id", default=None, help="Optional sequence to validate.")
    parser.add_argument("--video-id", default=None, help="Optional single video to validate.")
    parser.add_argument("--background-filename", default="background.jpg", help="Filename of the background image to validate.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = args.output_root.expanduser().resolve()
    if not output_root.exists():
        raise FileNotFoundError(f"Output root not found: {output_root}")

    background_filename = validate_background_filename(args.background_filename)
    summaries = [
        validate_video_dir(video_dir, background_filename=background_filename)
        for video_dir in iter_video_dirs(output_root, args.sequence_id, args.video_id)
    ]
    if not summaries:
        raise FileNotFoundError(f"No matching video outputs found under {output_root}")

    total_frames = sum(summary["checked_frames"] for summary in summaries)
    print(
        json.dumps(
            {
                "validated_videos": len(summaries),
                "validated_frames": total_frames,
                "output_root": str(output_root),
                "background_filename": background_filename,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
