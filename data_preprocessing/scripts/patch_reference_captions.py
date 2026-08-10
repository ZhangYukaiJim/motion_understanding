from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Iterator, Protocol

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

from motion_understanding.inference.vlm_hosts import build_vlm_host  # noqa: E402
from motion_understanding.inference.vlm_hosts.gemma3 import VLMGenerationBatchItem  # noqa: E402
from motion_understanding.utils.config import _load_yaml  # noqa: E402
from motion_understanding.utils.io import load_rgb_image  # noqa: E402
from preprocessing.datasets.egoexo4d_local import stable_take_shard  # noqa: E402
from preprocess_video_dataset import JsonlLogger, atomic_write_json, load_manifest, manifest_path, utc_now_iso  # noqa: E402
from validate_pose_image_dataset import load_json, validate_video_dir  # noqa: E402


REFERENCE_CAPTION_PIPELINE_VERSION = "reference_caption_v1"


class CaptionGenerator(Protocol):
    def generate_caption(self, *, prompt: str, frame_path: Path) -> str:
        ...

    def generate_captions(self, *, prompt: str, frame_paths: Sequence[Path], num_captions: int) -> list[list[str]]:
        ...


class NativeHostCaptionGenerator:
    def __init__(self, host) -> None:
        self.host = host
        self.model_key = f"{host.config.pretrained_model_name}__{host.config.vision_encoder_name}"

    def generate_caption(self, *, prompt: str, frame_path: Path) -> str:
        image = load_rgb_image(frame_path)
        result = self.host.generate(prompt=prompt, image=image, mode="native")
        return result.response

    def generate_captions(self, *, prompt: str, frame_paths: Sequence[Path], num_captions: int) -> list[list[str]]:
        if not frame_paths:
            return []
        batch_items: list[VLMGenerationBatchItem] = []
        for frame_path in frame_paths:
            image = load_rgb_image(frame_path)
            for _ in range(num_captions):
                batch_items.append(VLMGenerationBatchItem(prompt=prompt, image=image, mode="native"))
        results = self.host.generate_batch(batch_items)
        captions: list[list[str]] = []
        result_index = 0
        for _frame_path in frame_paths:
            per_frame: list[str] = []
            for _ in range(num_captions):
                per_frame.append(results[result_index].response)
                result_index += 1
            captions.append(per_frame)
        return captions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Patch existing datasets with native-VLM reference captions.")
    parser.add_argument("--output-root", type=Path, required=True, help="Existing dataset output root.")
    parser.add_argument("--vlm-config", type=Path, required=True, help="VLM host YAML config.")
    parser.add_argument("--prompt", type=str, default=None, help="Caption prompt.")
    parser.add_argument("--prompt-file", type=Path, default=None, help="Optional text file containing the prompt.")
    parser.add_argument("--sequence-id", default=None, help="Optional sequence filter.")
    parser.add_argument("--video-id", default=None, help="Optional single video filter; requires --sequence-id.")
    parser.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Optional comma-separated split filter based on manifest/video_meta split.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed frame directories.")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite existing reference_captions.json files.")
    parser.add_argument("--device", default=None, help="Optional VLM device override.")
    parser.add_argument("--batch-size", type=int, default=8, help="Number of frames to caption per VLM batch.")
    parser.add_argument("--num-captions", type=int, default=1, help="Number of captions to generate per frame.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature.")
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=False, help="Enable sampling.")
    parser.add_argument(
        "--allow-duplicate-captions",
        action="store_true",
        help="Allow duplicate captions when generating more than one caption.",
    )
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
    if args.prompt is not None and args.prompt_file is not None:
        parser.error("Use only one of --prompt or --prompt-file")
    try:
        args.splits = parse_split_filter(args.splits)
    except ValueError as exc:
        parser.error(str(exc))
    if args.num_captions < 1:
        parser.error("--num-captions must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.num_captions > 1 and not args.do_sample and not args.allow_duplicate_captions:
        parser.error("Generating multiple deterministic captions requires --allow-duplicate-captions or --do-sample")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, --shard-count)")
    return args


def parse_split_filter(raw_splits: str | None) -> tuple[str, ...] | None:
    if raw_splits is None:
        return None
    parts = [part.strip() for part in raw_splits.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("--splits must be a comma-separated list of non-empty split names")
    return tuple(parts)


def normalize_split_filter(raw_splits: str | Sequence[str] | None) -> tuple[str, ...] | None:
    if raw_splits is None:
        return None
    if isinstance(raw_splits, str):
        return parse_split_filter(raw_splits)
    splits = tuple(str(part).strip() for part in raw_splits)
    if not splits or any(not part for part in splits):
        raise ValueError("--splits must be a comma-separated list of non-empty split names")
    return splits


def iter_video_dirs(
    output_root: Path,
    sequence_id: str | None,
    video_id: str | None,
    *,
    splits: tuple[str, ...] | None = None,
) -> Iterator[Path]:
    split_set = set(splits or ())
    if video_id is not None:
        video_dir = (output_root / sequence_id / video_id).resolve()
        if split_set:
            video_meta = load_json(video_dir / "video_meta.json")
            if video_meta.get("split") not in split_set:
                return
        yield video_dir
        return
    manifest_file = manifest_path(output_root)
    if manifest_file.exists():
        manifest = load_manifest(output_root)
        for video_meta in manifest.get("videos", []):
            if sequence_id is not None and video_meta.get("sequence_id") != sequence_id:
                continue
            if split_set and video_meta.get("split") not in split_set:
                continue
            yield (output_root / video_meta["sequence_id"] / video_meta["video_id"]).resolve()
        return
    sequence_dirs = [output_root / sequence_id] if sequence_id is not None else sorted(output_root.iterdir())
    for sequence_dir in sequence_dirs:
        if not sequence_dir.exists() or not sequence_dir.is_dir() or sequence_dir.name.startswith("_"):
            continue
        for child in sorted(sequence_dir.iterdir()):
            if not child.is_dir() or not (child / "video_meta.json").exists():
                continue
            if split_set:
                video_meta = load_json(child / "video_meta.json")
                if video_meta.get("split") not in split_set:
                    continue
            yield child.resolve()


def patch_video_reference_captions(
    video_dir: Path,
    *,
    output_root: Path,
    generator: CaptionGenerator,
    model_key: str,
    prompt: str,
    generation_config: dict[str, Any],
    overwrite: bool,
    max_frames: int | None,
    batch_size: int = 1,
) -> dict[str, Any]:
    video_meta_path = video_dir / "video_meta.json"
    video_meta = load_json(video_meta_path)
    logger = JsonlLogger(output_root / "_logs" / f"{video_dir.parent.name}__{video_dir.name}.jsonl")
    logger.write("reference_caption_patch_started", sequence_id=video_dir.parent.name, video_id=video_dir.name, model_key=model_key)
    frames_dir = video_dir / "frames"
    frame_dirs = sorted(path for path in frames_dir.iterdir() if path.is_dir()) if frames_dir.exists() else []
    if max_frames is not None:
        frame_dirs = frame_dirs[:max_frames]

    try:
        pending_frame_dirs: list[Path] = []
        for frame_dir in frame_dirs:
            reference_path = frame_dir / "reference_captions.json"
            existing_payload = load_json(reference_path) if reference_path.exists() else None
            if existing_payload is not None and model_key in existing_payload.get("references", {}) and not overwrite:
                logger.write(
                    "frame_reference_caption_skipped_existing",
                    sequence_id=video_dir.parent.name,
                    video_id=video_dir.name,
                    frame_index=int(frame_dir.name),
                    model_key=model_key,
                )
                continue
            pending_frame_dirs.append(frame_dir)

        total_batches = (len(pending_frame_dirs) + batch_size - 1) // batch_size if pending_frame_dirs else 0
        for start in tqdm(range(0, len(pending_frame_dirs), batch_size), total=total_batches, desc=video_dir.name, unit="batch"):
            batch_frame_dirs = pending_frame_dirs[start : start + batch_size]
            frame_paths = [frame_dir / "frame.jpg" for frame_dir in batch_frame_dirs]
            captions_by_frame = _generate_captions_batch(
                generator=generator,
                prompt=prompt,
                frame_paths=frame_paths,
                num_captions=int(generation_config["num_captions"]),
            )
            for frame_dir, captions in zip(batch_frame_dirs, captions_by_frame, strict=True):
                reference_path = frame_dir / "reference_captions.json"
                existing_payload = load_json(reference_path) if reference_path.exists() else None
                payload = existing_payload or {
                    "schema_version": "reference_captions_v1",
                    "frame_index": int(frame_dir.name),
                    "references": {},
                }
                payload["frame_index"] = int(frame_dir.name)
                payload["references"][model_key] = {
                    "prompt": prompt,
                    "captions": captions,
                    "generation_config": generation_config,
                    "normalization": "caption_v1",
                    "created_at": utc_now_iso(),
                }
                atomic_write_json(reference_path, payload)
                logger.write(
                    "frame_reference_caption_written",
                    sequence_id=video_dir.parent.name,
                    video_id=video_dir.name,
                    frame_index=int(frame_dir.name),
                    model_key=model_key,
                    reference_captions_path=str(reference_path),
                )
    except Exception as exc:
        logger.write(
            "frame_reference_caption_failed",
            sequence_id=video_dir.parent.name,
            video_id=video_dir.name,
            model_key=model_key,
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        raise

    all_frame_dirs = sorted(path for path in frames_dir.iterdir() if path.is_dir()) if frames_dir.exists() else []
    model_frames = sum(
        1
        for frame_dir in all_frame_dirs
        if _frame_has_reference_model(frame_dir / "reference_captions.json", model_key=model_key)
    )
    video_meta["reference_caption_frames"] = int(model_frames)
    video_meta["reference_caption_models"] = sorted({*video_meta.get("reference_caption_models", []), model_key})
    if model_frames == len(all_frame_dirs):
        video_meta["reference_caption_pipeline_version"] = REFERENCE_CAPTION_PIPELINE_VERSION
    else:
        video_meta.pop("reference_caption_pipeline_version", None)
    video_meta["updated_at"] = utc_now_iso()
    atomic_write_json(video_meta_path, video_meta)
    validate_video_dir(video_dir)
    logger.write(
        "video_reference_caption_finished",
        sequence_id=video_dir.parent.name,
        video_id=video_dir.name,
        model_key=model_key,
        reference_caption_frames=model_frames,
    )
    return video_meta


def rewrite_manifest_reference_captions(output_root: Path, updated_videos: list[dict[str, Any]], *, model_key: str) -> None:
    manifest = load_manifest(output_root)
    videos_by_key = {
        (entry.get("sequence_id"), entry.get("video_id")): dict(entry)
        for entry in manifest.get("videos", [])
    }
    for video_meta in updated_videos:
        videos_by_key[(video_meta["sequence_id"], video_meta["video_id"])] = video_meta
    manifest["output_root"] = str(output_root)
    manifest["updated_at"] = utc_now_iso()
    manifest["videos"] = sorted(videos_by_key.values(), key=lambda item: (item["sequence_id"], item["video_id"]))
    manifest["reference_caption_models"] = sorted({*(manifest.get("reference_caption_models", []) or []), model_key})
    if manifest["videos"] and all(entry.get("reference_caption_pipeline_version") == REFERENCE_CAPTION_PIPELINE_VERSION for entry in manifest["videos"]):
        manifest["reference_caption_pipeline_version"] = REFERENCE_CAPTION_PIPELINE_VERSION
    else:
        manifest["reference_caption_pipeline_version"] = None
    atomic_write_json(manifest_path(output_root), manifest)


def build_generation_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "max_new_tokens": 96,
        "temperature": float(args.temperature),
        "do_sample": bool(args.do_sample),
        "num_captions": int(args.num_captions),
    }


def resolve_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file is not None:
        return args.prompt_file.expanduser().resolve().read_text(encoding="utf-8").strip()
    if args.prompt is not None:
        return args.prompt.strip()
    return "Write one concise sentence describing only the person's visible action. No reasoning, no bullet points, no extra commentary."


def build_generator(args: argparse.Namespace) -> tuple[CaptionGenerator, str]:
    vlm_config = _load_yaml(args.vlm_config.expanduser().resolve())
    if args.device is not None:
        vlm_config["device"] = args.device
    generation_overrides = build_generation_config(args)
    generation = dict(vlm_config.get("generation", {}))
    generation.update(
        {
            "max_new_tokens": generation_overrides["max_new_tokens"],
            "temperature": generation_overrides["temperature"],
            "do_sample": generation_overrides["do_sample"],
        }
    )
    vlm_config["generation"] = generation
    host = build_vlm_host(vlm_config)
    generator = NativeHostCaptionGenerator(host)
    return generator, generator.model_key


def run(args: argparse.Namespace, *, generator: CaptionGenerator | None = None, model_key: str | None = None) -> int:
    output_root = args.output_root.expanduser().resolve()
    if not output_root.exists():
        raise FileNotFoundError(f"Output root not found: {output_root}")
    split_filter = normalize_split_filter(getattr(args, "splits", None))
    resolved_generator, resolved_model_key = (generator, model_key) if generator is not None and model_key is not None else build_generator(args)
    prompt = resolve_prompt(args)
    generation_config = build_generation_config(args)
    updated_videos: list[dict[str, Any]] = []
    for video_dir in iter_video_dirs(output_root, args.sequence_id, args.video_id, splits=split_filter):
        shard_count = int(getattr(args, "shard_count", 1))
        shard_index = int(getattr(args, "shard_index", 0))
        if stable_take_shard(video_dir.parent.name, shard_count) != shard_index:
            continue
        updated_videos.append(
            patch_video_reference_captions(
                video_dir,
                output_root=output_root,
                generator=resolved_generator,
                model_key=resolved_model_key,
                prompt=prompt,
                generation_config=generation_config,
                overwrite=bool(args.overwrite),
                max_frames=args.max_frames,
                batch_size=int(args.batch_size),
            )
        )
    if not updated_videos:
        raise FileNotFoundError(f"No matching video outputs found under {output_root}")
    if not bool(getattr(args, "skip_manifest_rewrite", False)):
        rewrite_manifest_reference_captions(output_root, updated_videos, model_key=resolved_model_key)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run(args)


def _frame_has_reference_model(reference_path: Path, *, model_key: str) -> bool:
    if not reference_path.exists():
        return False
    payload = load_json(reference_path)
    references = payload.get("references", {})
    return model_key in references


def _generate_captions_batch(
    *,
    generator: CaptionGenerator,
    prompt: str,
    frame_paths: Sequence[Path],
    num_captions: int,
) -> list[list[str]]:
    if hasattr(generator, "generate_captions"):
        return generator.generate_captions(prompt=prompt, frame_paths=frame_paths, num_captions=num_captions)
    return [
        [generator.generate_caption(prompt=prompt, frame_path=frame_path) for _ in range(num_captions)]
        for frame_path in frame_paths
    ]


if __name__ == "__main__":
    raise SystemExit(main())
