from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Iterator, Protocol

import torch

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):  # type: ignore[no-redef]
        return iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
for candidate in (SRC_ROOT, PREPROCESSING_SRC_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from motion_understanding.data.teacher_embeddings import (  # noqa: E402
    TEACHER_EMBEDDING_SCHEMA_VERSION,
    save_teacher_embedding,
    teacher_embedding_key,
    teacher_embedding_path,
)
from motion_understanding.data.transforms import build_image_transform  # noqa: E402
from motion_understanding.models import build_pose_image_encoder_config, build_teacher  # noqa: E402
from motion_understanding.utils.config import load_experiment_config  # noqa: E402
from motion_understanding.utils.io import load_rgb_image  # noqa: E402
from preprocessing.datasets.egoexo4d_local import stable_take_shard  # noqa: E402
from preprocess_video_dataset import JsonlLogger, atomic_write_json, load_manifest, manifest_path, utc_now_iso  # noqa: E402
from validate_pose_image_dataset import load_json, validate_video_dir  # noqa: E402


class TeacherEncoder(Protocol):
    config: Any

    def encode_image(self, image: Any) -> torch.Tensor:
        ...


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Patch existing datasets with cached teacher image embeddings.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML config containing model.teacher_config.")
    parser.add_argument("--output-root", type=Path, required=True, help="Existing dataset output root.")
    parser.add_argument("--sequence-id", default=None, help="Optional sequence filter.")
    parser.add_argument("--video-id", default=None, help="Optional single video filter; requires --sequence-id.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed frame directories per video.")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite existing teacher embedding files.")
    parser.add_argument("--device", default=None, help="Optional torch device override.")
    parser.add_argument("--batch-size", type=int, default=8, help="Frame image batch size.")
    parser.add_argument("--shard-count", type=int, default=1, help="Deterministic sequence-level shard count.")
    parser.add_argument("--shard-index", type=int, default=0, help="Deterministic sequence-level shard index.")
    parser.add_argument("--skip-manifest-rewrite", action="store_true", help="Skip the final manifest rewrite.")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.video_id is not None and args.sequence_id is None:
        parser.error("--video-id requires --sequence-id")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be >= 1 when provided")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, --shard-count)")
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


def build_teacher_from_experiment(config_path: Path, device: str | None) -> tuple[TeacherEncoder, dict[str, Any], str]:
    experiment = load_experiment_config(config_path.expanduser().resolve())
    model_config = build_pose_image_encoder_config(experiment["model"])
    teacher_config = dict(model_config.teacher or {})
    key = teacher_embedding_key(teacher_config)
    teacher = build_teacher(teacher_config or None)
    if device is not None:
        teacher.to(torch.device(device))
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    return teacher, teacher_config, key


def patch_video_teacher_embeddings(
    video_dir: Path,
    *,
    output_root: Path,
    teacher: TeacherEncoder,
    teacher_config: dict[str, Any],
    model_key: str,
    overwrite: bool,
    max_frames: int | None,
    batch_size: int,
) -> dict[str, Any]:
    video_meta_path = video_dir / "video_meta.json"
    video_meta = load_json(video_meta_path)
    logger = JsonlLogger(output_root / "_logs" / f"{video_dir.parent.name}__{video_dir.name}.jsonl")
    logger.write("teacher_embedding_patch_started", sequence_id=video_dir.parent.name, video_id=video_dir.name, model_key=model_key)

    frames_dir = video_dir / "frames"
    all_frame_dirs = sorted(path for path in frames_dir.iterdir() if path.is_dir()) if frames_dir.exists() else []
    frame_dirs = all_frame_dirs[:max_frames] if max_frames is not None else all_frame_dirs
    transform = build_image_transform(int(teacher_config.get("image_size", getattr(teacher.config, "image_size", 224))))

    try:
        pending = [frame_dir for frame_dir in frame_dirs if overwrite or not teacher_embedding_path(frame_dir, model_key).exists()]
        for start in tqdm(range(0, len(pending), batch_size), total=(len(pending) + batch_size - 1) // batch_size, desc=video_dir.name, unit="batch"):
            batch_dirs = pending[start : start + batch_size]
            images = torch.stack([transform(load_rgb_image(frame_dir / "frame.jpg")) for frame_dir in batch_dirs], dim=0)
            with torch.no_grad():
                tokens = teacher.encode_image(images).detach().cpu()
            if tokens.ndim != 3 or tokens.shape[0] != len(batch_dirs):
                raise ValueError(f"Teacher returned shape {tuple(tokens.shape)} for batch size {len(batch_dirs)}")
            for frame_dir, frame_tokens in zip(batch_dirs, tokens, strict=True):
                output_path = teacher_embedding_path(frame_dir, model_key)
                save_teacher_embedding(
                    output_path,
                    frame_tokens,
                    {
                        "teacher_name": str(teacher_config.get("name", getattr(teacher.config, "name", ""))),
                        "pretrained_model_name": str(teacher_config.get("pretrained_model_name", "")),
                        "image_size": int(teacher_config.get("image_size", getattr(teacher.config, "image_size", 0))),
                        "num_tokens": int(frame_tokens.shape[0]),
                        "token_dim": int(frame_tokens.shape[1]),
                        "source_image": "frame.jpg",
                        "schema_version": TEACHER_EMBEDDING_SCHEMA_VERSION,
                    },
                )
                logger.write(
                    "frame_teacher_embedding_written",
                    sequence_id=video_dir.parent.name,
                    video_id=video_dir.name,
                    frame_index=int(frame_dir.name),
                    model_key=model_key,
                    teacher_embedding_path=str(output_path),
                )
        for frame_dir in frame_dirs:
            if not overwrite and teacher_embedding_path(frame_dir, model_key).exists() and frame_dir not in pending:
                logger.write(
                    "frame_teacher_embedding_skipped_existing",
                    sequence_id=video_dir.parent.name,
                    video_id=video_dir.name,
                    frame_index=int(frame_dir.name),
                    model_key=model_key,
                )
    except Exception as exc:
        logger.write(
            "teacher_embedding_patch_failed",
            sequence_id=video_dir.parent.name,
            video_id=video_dir.name,
            model_key=model_key,
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        raise

    model_frames = sum(1 for frame_dir in all_frame_dirs if teacher_embedding_path(frame_dir, model_key).exists())
    video_meta["teacher_embedding_frames"] = int(model_frames)
    video_meta["teacher_embedding_models"] = sorted({*video_meta.get("teacher_embedding_models", []), model_key})
    if model_frames == len(all_frame_dirs):
        video_meta["teacher_embedding_pipeline_version"] = TEACHER_EMBEDDING_SCHEMA_VERSION
    else:
        video_meta.pop("teacher_embedding_pipeline_version", None)
    video_meta["updated_at"] = utc_now_iso()
    atomic_write_json(video_meta_path, video_meta)
    validate_video_dir(video_dir)
    logger.write(
        "video_teacher_embedding_finished",
        sequence_id=video_dir.parent.name,
        video_id=video_dir.name,
        model_key=model_key,
        teacher_embedding_frames=model_frames,
    )
    return video_meta


def rewrite_manifest_teacher_embeddings(output_root: Path, updated_videos: list[dict[str, Any]], *, model_key: str) -> None:
    manifest = load_manifest(output_root)
    videos_by_key = {(entry.get("sequence_id"), entry.get("video_id")): dict(entry) for entry in manifest.get("videos", [])}
    for video_meta in updated_videos:
        videos_by_key[(video_meta["sequence_id"], video_meta["video_id"])] = video_meta
    manifest["output_root"] = str(output_root)
    manifest["updated_at"] = utc_now_iso()
    manifest["videos"] = sorted(videos_by_key.values(), key=lambda item: (item["sequence_id"], item["video_id"]))
    manifest["teacher_embedding_models"] = sorted({*(manifest.get("teacher_embedding_models", []) or []), model_key})
    if manifest["videos"] and all(entry.get("teacher_embedding_pipeline_version") == TEACHER_EMBEDDING_SCHEMA_VERSION for entry in manifest["videos"]):
        manifest["teacher_embedding_pipeline_version"] = TEACHER_EMBEDDING_SCHEMA_VERSION
    else:
        manifest["teacher_embedding_pipeline_version"] = None
    atomic_write_json(manifest_path(output_root), manifest)


def run(args: argparse.Namespace, *, teacher: TeacherEncoder | None = None, teacher_config: dict[str, Any] | None = None, model_key: str | None = None) -> int:
    output_root = args.output_root.expanduser().resolve()
    if not output_root.exists():
        raise FileNotFoundError(f"Output root not found: {output_root}")
    if teacher is None or teacher_config is None or model_key is None:
        teacher, teacher_config, model_key = build_teacher_from_experiment(args.config, args.device)
    updated_videos: list[dict[str, Any]] = []
    for video_dir in iter_video_dirs(output_root, args.sequence_id, args.video_id):
        shard_count = int(getattr(args, "shard_count", 1))
        shard_index = int(getattr(args, "shard_index", 0))
        if stable_take_shard(video_dir.parent.name, shard_count) != shard_index:
            continue
        updated_videos.append(
            patch_video_teacher_embeddings(
                video_dir,
                output_root=output_root,
                teacher=teacher,
                teacher_config=teacher_config,
                model_key=model_key,
                overwrite=bool(args.overwrite),
                max_frames=args.max_frames,
                batch_size=int(args.batch_size),
            )
        )
    if not updated_videos:
        raise FileNotFoundError(f"No matching video outputs found under {output_root}")
    if not bool(getattr(args, "skip_manifest_rewrite", False)):
        rewrite_manifest_teacher_embeddings(output_root, updated_videos, model_key=model_key)
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
