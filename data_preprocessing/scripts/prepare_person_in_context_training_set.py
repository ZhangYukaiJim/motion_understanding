from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
for candidate in (SRC_ROOT, PREPROCESSING_SRC_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from motion_understanding.utils.io import load_manifest  # noqa: E402
from patch_pose_mesh_depth import run as run_depth_patch  # noqa: E402
from patch_reference_captions import run as run_reference_caption_patch  # noqa: E402
from patch_teacher_embeddings import run as run_teacher_embedding_patch  # noqa: E402
from preprocess_person_in_context import run as run_preprocess  # noqa: E402
from preprocess_person_in_context import normalize_optional_subdir  # noqa: E402
from validate_pose_image_dataset import main as validate_dataset_main  # noqa: E402


DEFAULT_INPUT_ROOT = Path("/opt/data/person-in-context-sample")
DEFAULT_OUTPUT_ROOT = Path("/opt/data/person_in_context_pose")
DEFAULT_CHECKPOINT_ROOT = Path("/opt/data/SAM_3dbody_checkpoints")
DEFAULT_SAM3_CHECKPOINT = Path("/opt/data/SAM3_checkpoint")
DEFAULT_CAPTION_PROMPT = (
    "Describe the visible human activity in this image in one or two concise sentences. "
    "Account for all people or groups, mentioning their main actions, important interactions, and relevant objects "
    "or scene context when clearly visible. State only what can be observed; do not infer identities, intentions, "
    "or hidden events."
)
DEFAULT_CAPTION_SPLITS = ("val", "test")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare Person in Context training data with optional depth, teacher embeddings, captions, and validation.",
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--sam3-checkpoint", type=Path, default=DEFAULT_SAM3_CHECKPOINT)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--image-glob", default="*.jpg")
    parser.add_argument("--sequence-id", default="person_in_context_sample")
    parser.add_argument("--image-subdir", default="img")
    parser.add_argument("--annotation-subdir", default="ann")
    parser.add_argument("--video-id", default=None)
    parser.add_argument("--max-images-per-split", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--depth-znear", type=float, default=0.05)
    parser.add_argument("--depth-zfar", type=float, default=50.0)
    parser.add_argument("--experiment-config", type=Path, default=None)
    parser.add_argument("--vlm-config", type=Path, default=None)
    parser.add_argument("--teacher-batch-size", type=int, default=8)
    parser.add_argument("--caption-batch-size", type=int, default=8)
    parser.add_argument("--caption-num-captions", type=int, default=1)
    parser.add_argument("--caption-temperature", type=float, default=0.0)
    parser.add_argument("--caption-do-sample", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--caption-prompt", type=str, default=None)
    parser.add_argument("--caption-prompt-file", type=Path, default=None)
    parser.add_argument("--caption-splits", type=str, default=",".join(DEFAULT_CAPTION_SPLITS))
    parser.add_argument("--caption-device", default=None)
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-depth", action="store_true")
    parser.add_argument("--skip-teacher-embeddings", action="store_true")
    parser.add_argument("--skip-reference-captions", action="store_true")
    parser.add_argument("--skip-validate", action="store_true")
    return parser


def parse_comma_separated_list(raw: str, *, field_name: str) -> tuple[str, ...]:
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"{field_name} must be a comma-separated list of non-empty values")
    return tuple(parts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.image_subdir = normalize_optional_subdir(args.image_subdir)
    args.annotation_subdir = normalize_optional_subdir(args.annotation_subdir)
    if args.video_id is not None and args.sequence_id is None:
        parser.error("--video-id requires --sequence-id")
    if args.max_images_per_split is not None and args.max_images_per_split < 1:
        parser.error("--max-images-per-split must be >= 1 when provided")
    if args.depth_znear <= 0:
        parser.error("--depth-znear must be > 0")
    if args.depth_zfar <= args.depth_znear:
        parser.error("--depth-zfar must be greater than --depth-znear")
    if args.teacher_batch_size < 1:
        parser.error("--teacher-batch-size must be >= 1")
    if args.caption_batch_size < 1:
        parser.error("--caption-batch-size must be >= 1")
    if args.caption_num_captions < 1:
        parser.error("--caption-num-captions must be >= 1")
    if args.caption_prompt is not None and args.caption_prompt_file is not None:
        parser.error("Use only one of --caption-prompt or --caption-prompt-file")
    if not args.skip_teacher_embeddings and args.experiment_config is None:
        parser.error("--experiment-config is required unless --skip-teacher-embeddings is set")
    if not args.skip_reference_captions and args.vlm_config is None:
        parser.error("--vlm-config is required unless --skip-reference-captions is set")
    if args.caption_num_captions > 1 and not args.caption_do_sample:
        parser.error(
            "Generating multiple deterministic captions requires sampling; set --caption-do-sample or reduce --caption-num-captions to 1"
        )
    try:
        args.requested_splits = parse_comma_separated_list(args.splits, field_name="--splits")
        args.caption_split_values = parse_comma_separated_list(args.caption_splits, field_name="--caption-splits")
    except ValueError as exc:
        parser.error(str(exc))
    return args


def build_preprocess_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        input_root=args.input_root,
        output_root=args.output_root,
        checkpoint_root=args.checkpoint_root,
        sam3_checkpoint=args.sam3_checkpoint,
        moge_path=None,
        device=args.device,
        splits=",".join(args.requested_splits),
        image_glob=args.image_glob,
        sequence_id=args.sequence_id,
        image_subdir=args.image_subdir,
        annotation_subdir=args.annotation_subdir,
        max_images_per_split=args.max_images_per_split,
        bbox_thresh=0.5,
        nms_thresh=0.3,
        mask_match_iou_thresh=0.1,
        missing_mask_policy="skip_person",
        background_fill="median",
        background_mask_dilate=8,
        overwrite=args.overwrite,
        jpeg_quality=95,
    )


def build_depth_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        output_root=args.output_root,
        checkpoint_root=args.checkpoint_root,
        sequence_id=args.sequence_id,
        video_id=args.video_id,
        device=args.device,
        overwrite=args.overwrite,
        max_frames=None,
        depth_znear=args.depth_znear,
        depth_zfar=args.depth_zfar,
    )


def build_teacher_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        config=args.experiment_config,
        output_root=args.output_root,
        sequence_id=args.sequence_id,
        video_id=args.video_id,
        max_frames=None,
        overwrite=args.overwrite,
        device=args.device,
        batch_size=args.teacher_batch_size,
    )


def build_caption_args(args: argparse.Namespace) -> argparse.Namespace:
    prompt = args.caption_prompt
    if prompt is None and args.caption_prompt_file is None:
        prompt = DEFAULT_CAPTION_PROMPT
    return argparse.Namespace(
        output_root=args.output_root,
        vlm_config=args.vlm_config,
        prompt=prompt,
        prompt_file=args.caption_prompt_file,
        sequence_id=args.sequence_id,
        video_id=args.video_id,
        splits=",".join(args.caption_split_values),
        max_frames=None,
        overwrite=args.overwrite,
        device=args.caption_device if args.caption_device is not None else args.device,
        batch_size=args.caption_batch_size,
        num_captions=args.caption_num_captions,
        temperature=args.caption_temperature,
        do_sample=args.caption_do_sample,
        allow_duplicate_captions=False,
    )


def load_manifest_counts(output_root: Path) -> dict[str, int]:
    manifest = load_manifest(output_root)
    counts: dict[str, int] = {}
    for video_meta in manifest.get("videos", []):
        split = str(video_meta.get("split", ""))
        if not split:
            continue
        counts[split] = counts.get(split, 0) + 1
    return counts


def enforce_nonempty_requested_splits(args: argparse.Namespace) -> dict[str, int]:
    split_counts = load_manifest_counts(args.output_root)
    empty_splits = [split for split in args.requested_splits if split_counts.get(split, 0) == 0]
    if empty_splits:
        joined = ", ".join(empty_splits)
        raise RuntimeError(f"Preprocessing produced zero videos for requested split(s): {joined}")
    return split_counts


def build_validation_argv(args: argparse.Namespace) -> list[str]:
    argv = ["--output-root", str(args.output_root)]
    if args.sequence_id is not None:
        argv.extend(["--sequence-id", args.sequence_id])
    if args.video_id is not None:
        argv.extend(["--video-id", args.video_id])
    return argv


def build_summary(
    *,
    args: argparse.Namespace,
    stages_ran: list[str],
    validation_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    split_counts = load_manifest_counts(args.output_root)
    summary = {
        "output_root": str(args.output_root.expanduser().resolve()),
        "sequence_id": args.sequence_id,
        "video_id": args.video_id,
        "requested_splits": list(args.requested_splits),
        "caption_splits": list(args.caption_split_values),
        "stages_ran": stages_ran,
        "split_video_counts": split_counts,
        "total_videos": sum(split_counts.values()),
    }
    if validation_summary is not None:
        summary["validation"] = validation_summary
    return summary


def run(args: argparse.Namespace) -> int:
    output_root = args.output_root.expanduser().resolve()
    args.output_root = output_root
    args.input_root = args.input_root.expanduser().resolve()
    args.checkpoint_root = args.checkpoint_root.expanduser().resolve()
    args.sam3_checkpoint = args.sam3_checkpoint.expanduser().resolve()
    if args.experiment_config is not None:
        args.experiment_config = args.experiment_config.expanduser().resolve()
    if args.vlm_config is not None:
        args.vlm_config = args.vlm_config.expanduser().resolve()
    if args.caption_prompt_file is not None:
        args.caption_prompt_file = args.caption_prompt_file.expanduser().resolve()

    stages_ran: list[str] = []
    validation_summary: dict[str, Any] | None = None

    if not args.skip_preprocess:
        run_preprocess(build_preprocess_args(args))
        stages_ran.append("preprocess")
        enforce_nonempty_requested_splits(args)
    elif not output_root.exists():
        raise FileNotFoundError(f"Output root not found: {output_root}")

    if not args.skip_depth:
        run_depth_patch(build_depth_args(args))
        stages_ran.append("depth")

    if not args.skip_teacher_embeddings:
        run_teacher_embedding_patch(build_teacher_args(args))
        stages_ran.append("teacher_embeddings")

    if not args.skip_reference_captions:
        run_reference_caption_patch(build_caption_args(args))
        stages_ran.append("reference_captions")

    if not args.skip_validate:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            validate_dataset_main(build_validation_argv(args))
        validation_output = buffer.getvalue().strip()
        if validation_output:
            validation_summary = json.loads(validation_output)
        stages_ran.append("validate")

    print(json.dumps(build_summary(args=args, stages_ran=stages_ran, validation_summary=validation_summary), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
