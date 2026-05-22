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
    require_reference_captions: bool = False,
    require_teacher_embeddings: bool = False,
    teacher_embedding_models: list[str] | None = None,
) -> dict[str, Any]:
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

    background_link = frame_dir / "background.jpg"
    if not background_link.is_symlink():
        raise ValueError(f"Frame background link is not a symlink: {background_link}")
    link_target = os.readlink(background_link)
    if os.path.isabs(link_target):
        raise ValueError(f"Frame background symlink must be relative: {background_link} -> {link_target}")
    resolved_background = background_link.resolve(strict=True)
    if resolved_background.name != "background.jpg":
        raise ValueError(f"Unexpected background symlink target for {background_link}: {resolved_background}")

    frame_path = frame_dir / "frame.jpg"
    frame_size = read_image_size(frame_path)
    if frame_size != expected_resolution:
        raise ValueError(
            f"Frame resolution mismatch for {frame_path}: {frame_size} != {expected_resolution}"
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

    return {
        "frame_index": expected_frame_index,
        "num_persons": detection_record.num_persons,
    }


def validate_video_dir(video_dir: Path) -> dict[str, Any]:
    video_dir = video_dir.expanduser().resolve()
    if not video_dir.exists():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")

    video_meta_path = video_dir / "video_meta.json"
    if not video_meta_path.exists():
        raise FileNotFoundError(f"Missing video_meta.json: {video_meta_path}")
    video_meta = load_json(video_meta_path)

    resolution = tuple(int(value) for value in video_meta["resolution"])
    if len(resolution) != 2:
        raise ValueError(f"Invalid resolution in {video_meta_path}: {video_meta.get('resolution')}")

    background_path = video_dir / "background.jpg"
    if not background_path.exists():
        raise FileNotFoundError(f"Missing background image: {background_path}")
    background_size = read_image_size(background_path)
    if background_size != resolution:
        raise ValueError(
            f"Background resolution mismatch for {background_path}: {background_size} != {resolution}"
        )

    require_depth = video_meta.get("depth_pipeline_version") is not None
    require_reference_captions = video_meta.get("reference_caption_pipeline_version") is not None
    require_teacher_embeddings = video_meta.get("teacher_embedding_pipeline_version") is not None
    teacher_embedding_models = list(video_meta.get("teacher_embedding_models", []) or [])
    frames_dir = video_dir / "frames"
    frame_dirs = []
    if frames_dir.exists():
        frame_dirs = sorted(path for path in frames_dir.iterdir() if path.is_dir())

    checked_frames = 0
    for frame_dir in frame_dirs:
        validate_frame_dir(
            frame_dir,
            resolution,
            require_depth=require_depth,
            require_reference_captions=require_reference_captions,
            require_teacher_embeddings=require_teacher_embeddings,
            teacher_embedding_models=teacher_embedding_models,
        )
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

    if int(video_meta["total_frames"]) < kept_frames + 1:
        raise ValueError(
            f"total_frames is too small for {video_dir}: {video_meta['total_frames']} < {kept_frames + 1}"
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
        "background_path": str(background_path),
    }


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = args.output_root.expanduser().resolve()
    if not output_root.exists():
        raise FileNotFoundError(f"Output root not found: {output_root}")

    summaries = [validate_video_dir(video_dir) for video_dir in iter_video_dirs(output_root, args.sequence_id, args.video_id)]
    if not summaries:
        raise FileNotFoundError(f"No matching video outputs found under {output_root}")

    total_frames = sum(summary["checked_frames"] for summary in summaries)
    print(
        json.dumps(
            {
                "validated_videos": len(summaries),
                "validated_frames": total_frames,
                "output_root": str(output_root),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
