from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import sys
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
SRC_ROOT = REPO_ROOT / "src"
for candidate in (PREPROCESSING_SRC_ROOT, SRC_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from motion_understanding.inference.vlm_hosts import build_vlm_host  # noqa: E402
from motion_understanding.utils.config import _load_yaml  # noqa: E402
from preprocessing.datasets.penn_action import (  # noqa: E402
    PENN_ACTION_CLASSES,
    PennActionDataset,
    PennActionSequence,
)
from preprocessing.detectors.sam3d_body import SAM3DBodyWrapper  # noqa: E402
from preprocessing.rendering import (  # noqa: E402
    MeshRgbRenderConfig,
    MeshRgbRenderer,
    composite_mesh_rgba,
    extract_mhr_faces,
)


CONDITIONS = ("rgb", "mesh_overlay", "mesh_only")
PROMPT_MODES = ("open_ended", "closed_set")
PREPARE_PIPELINE_VERSION = "penn_action_shaded_mhr_v1"
INFERENCE_PIPELINE_VERSION = "penn_action_gemma3_prompts_v1"
CONDITION_LABELS = {
    "rgb": "Original RGB",
    "mesh_overlay": "Shaded MHR mesh with RGB background",
    "mesh_only": "Shaded MHR mesh only",
}
PROFILE_LABELS = {
    "baseline": "Baseline",
    "condition_v1": "Condition-aware v1",
    "condition_v2": "Condition-aware v2",
    "cot": "CoT",
    "fewshot": "Few-shot",
    "cot_fewshot": "CoT + few-shot",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and evaluate a Penn Action shaded-MHR mesh VLM demo."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/eval/penn_action_mesh_demo.yaml",
    )
    parser.add_argument("--stage", choices=("prepare", "infer", "report", "all"), default="all")
    parser.add_argument("--action", action="append", default=None, help="Action allowlist; repeat as needed.")
    parser.add_argument("--samples-per-class", type=int, default=None)
    parser.add_argument("--frames-per-clip", type=int, default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--mesh-device", default="cuda:0")
    parser.add_argument("--vlm-device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if args.samples_per_class is not None and args.samples_per_class < 1:
        raise ValueError("--samples-per-class must be positive")
    if args.frames_per_clip is not None and args.frames_per_clip < 2:
        raise ValueError("--frames-per-clip must be at least 2")
    if args.max_clips is not None and args.max_clips < 1:
        raise ValueError("--max-clips must be positive")
    return args


def load_config(path: Path) -> dict[str, Any]:
    config_path = path.expanduser().resolve()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Penn Action demo config must be a mapping: {config_path}")
    payload["_config_path"] = str(config_path)
    return payload


def resolve_config(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    resolved = dict(config)
    resolved["dataset_root"] = str(Path(config["dataset_root"]).expanduser().resolve())
    resolved["output_root"] = str(Path(config["output_root"]).expanduser().resolve())
    resolved["checkpoint_root"] = str(Path(config["checkpoint_root"]).expanduser().resolve())
    vlm_config_path = Path(config["vlm_config"])
    if not vlm_config_path.is_absolute():
        vlm_config_path = (REPO_ROOT / vlm_config_path).resolve()
    resolved["vlm_config"] = str(vlm_config_path)
    resolved["actions"] = list(args.action or config.get("actions", PENN_ACTION_CLASSES))
    resolved["samples_per_class"] = int(args.samples_per_class or config.get("samples_per_class", 10))
    resolved["frames_per_clip"] = int(args.frames_per_clip or config.get("frames_per_clip", 16))
    if resolved["frames_per_clip"] < 2:
        raise ValueError("frames_per_clip must be at least 2")
    if args.vlm_device is not None:
        resolved.setdefault("vlm", {})["device"] = args.vlm_device
    return resolved


def prepare_demo(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(config["output_root"])
    artifacts_root = output_root / "artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)
    _set_current_cuda_device(args.mesh_device)
    dataset = PennActionDataset(config["dataset_root"])
    sequences = dataset.select_sequences(
        actions=config["actions"],
        split=str(config.get("split", "test")),
        samples_per_class=int(config["samples_per_class"]),
    )
    if args.max_clips is not None:
        sequences = sequences[: args.max_clips]
    if not sequences:
        raise ValueError("No Penn Action clips selected")

    detector = SAM3DBodyWrapper(
        config["checkpoint_root"],
        repo_root=REPO_ROOT,
        device=args.mesh_device,
        detector_name="none",
        bbox_thr=0.0,
        nms_thr=1.0,
        use_mask=False,
    )
    faces = extract_mhr_faces(detector._load_estimator())
    clip_records: list[dict[str, Any]] = []
    for sequence in tqdm(sequences, desc="Penn Action clips", unit="clip"):
        clip_records.append(
            _prepare_sequence(
                sequence,
                artifacts_root=artifacts_root,
                detector=detector,
                faces=faces,
                frames_per_clip=int(config["frames_per_clip"]),
                bbox_padding_fraction=float(config.get("bbox_padding_fraction", 0.05)),
                mesh_config=dict(config.get("mesh", {})),
                overwrite=args.overwrite,
            )
        )

    manifest = {
        "name": config.get("name", "penn_action_mesh_demo"),
        "dataset": "Penn Action",
        "dataset_root": config["dataset_root"],
        "config_path": config["_config_path"],
        "conditions": list(CONDITIONS),
        "prompt_modes": list(PROMPT_MODES),
        "action_labels": list(PENN_ACTION_CLASSES),
        "frames_per_clip": int(config["frames_per_clip"]),
        "prepare_pipeline_version": PREPARE_PIPELINE_VERSION,
        "clips": clip_records,
    }
    _write_json(output_root / "manifest.json", manifest)
    return manifest


def _prepare_sequence(
    sequence: PennActionSequence,
    *,
    artifacts_root: Path,
    detector: SAM3DBodyWrapper,
    faces: np.ndarray,
    frames_per_clip: int,
    bbox_padding_fraction: float,
    mesh_config: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    clip_dir = artifacts_root / sequence.action / sequence.sequence_id
    frame_indices = sequence.sample_frame_indices(frames_per_clip)
    frame_records: list[dict[str, Any]] = []
    renderer: MeshRgbRenderer | None = None
    try:
        for sample_index, source_index in enumerate(frame_indices):
            frame_dir = clip_dir / "frames" / f"{sample_index:03d}"
            expected = [frame_dir / f"{condition}.png" for condition in CONDITIONS]
            expected.extend([frame_dir / "mhr_pose.npz", frame_dir / "metadata.json"])
            if not overwrite and all(path.is_file() for path in expected):
                cached_metadata = _load_json(frame_dir / "metadata.json")
                if _frame_cache_matches(cached_metadata, source_frame_index=source_index):
                    frame_records.append(cached_metadata)
                    continue

            frame_dir.mkdir(parents=True, exist_ok=True)
            frame_rgb = np.asarray(Image.open(sequence.frame_paths[source_index]).convert("RGB"))
            height, width = frame_rgb.shape[:2]
            if (width, height) != sequence.image_size:
                raise ValueError(
                    f"Penn Action frame size mismatch for {sequence.sequence_id}: "
                    f"annotation={sequence.image_size}, image={(width, height)}"
                )
            bbox = _pad_bbox(
                sequence.bbox_xyxy[source_index],
                image_size=sequence.image_size,
                fraction=bbox_padding_fraction,
            )
            detections = detector.process_image(frame_rgb, bboxes_xyxy=bbox[None, :])
            if len(detections) != 1:
                raise RuntimeError(
                    f"Expected one MHR result for Penn Action {sequence.sequence_id} frame {source_index}, "
                    f"got {len(detections)}"
                )
            pose_arrays = detector.stack_pose_arrays(detections)
            intrinsic = _intrinsic_from_detection(detections[0], image_size=sequence.image_size)
            if renderer is None:
                renderer = MeshRgbRenderer(
                    faces=faces,
                    image_size=sequence.image_size,
                    intrinsic=intrinsic,
                    config=_mesh_render_config(mesh_config),
                )
            world_vertices = _world_vertices(pose_arrays)
            mesh_rgba = renderer.render_rgba(world_vertices, intrinsic=intrinsic)
            mesh_overlay = composite_mesh_rgba(mesh_rgba, frame_rgb)
            mesh_only = composite_mesh_rgba(mesh_rgba, np.zeros_like(frame_rgb))

            _save_rgb(frame_dir / "rgb.png", frame_rgb)
            _save_rgb(frame_dir / "mesh_overlay.png", mesh_overlay)
            _save_rgb(frame_dir / "mesh_only.png", mesh_only)
            np.savez_compressed(frame_dir / "mhr_pose.npz", **pose_arrays)
            metadata = {
                "pipeline_version": PREPARE_PIPELINE_VERSION,
                "sample_index": sample_index,
                "source_frame_index": source_index,
                "source_frame_path": str(sequence.frame_paths[source_index]),
                "bbox_xyxy": bbox.astype(float).tolist(),
                "intrinsic": intrinsic.astype(float).tolist(),
                "condition_paths": {
                    condition: str((frame_dir / f"{condition}.png").resolve())
                    for condition in CONDITIONS
                },
                "pose_path": str((frame_dir / "mhr_pose.npz").resolve()),
            }
            _write_json(frame_dir / "metadata.json", metadata)
            frame_records.append(metadata)
    finally:
        if renderer is not None:
            renderer.close()

    return {
        "sequence_id": sequence.sequence_id,
        "action": sequence.action,
        "split": sequence.split,
        "viewpoint": sequence.viewpoint,
        "num_source_frames": sequence.num_frames,
        "original_source_frames": sequence.source_num_frames,
        "dropped_tail_frames": sequence.dropped_tail_frames,
        "mean_visible_joint_fraction": sequence.mean_visible_joint_fraction,
        "mean_bbox_area_fraction": sequence.mean_bbox_area_fraction,
        "quality_score": sequence.quality_score,
        "image_size": list(sequence.image_size),
        "annotation_image_size": list(sequence.annotation_image_size),
        "frame_indices": list(frame_indices),
        "frames": frame_records,
    }


def run_inference(config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    output_root = Path(config["output_root"])
    manifest = _load_json(output_root / "manifest.json")
    predictions_path = output_root / "predictions.jsonl"
    if args.overwrite and predictions_path.exists():
        predictions_path.unlink()
    existing = _load_jsonl(predictions_path) if predictions_path.is_file() else []
    clips_by_id = {clip["sequence_id"]: clip for clip in manifest["clips"]}
    existing = [
        record
        for record in existing
        if record.get("sequence_id") in clips_by_id
        and _prediction_cache_matches(record, clip=clips_by_id[record["sequence_id"]])
    ]
    _write_jsonl(predictions_path, existing)
    existing_by_key = {
        (record["sequence_id"], record["condition"], record["prompt_mode"]): record
        for record in existing
    }

    vlm_config = _load_yaml(config["vlm_config"])
    vlm_overrides = dict(config.get("vlm", {}))
    if vlm_overrides.get("device") is not None:
        vlm_config["device"] = vlm_overrides["device"]
    if vlm_overrides.get("torch_dtype") is not None:
        vlm_config["torch_dtype"] = vlm_overrides["torch_dtype"]
    vlm_config.setdefault("generation", {})["max_new_tokens"] = int(
        vlm_overrides.get("max_new_tokens", 96)
    )
    vlm_config["generation"]["do_sample"] = False
    host = build_vlm_host(vlm_config)

    all_records = list(existing)
    for clip in tqdm(manifest["clips"], desc="VLM clips", unit="clip"):
        for condition in CONDITIONS:
            images = [
                Image.open(frame["condition_paths"][condition]).convert("RGB")
                for frame in clip["frames"]
            ]
            try:
                for prompt_mode in PROMPT_MODES:
                    key = (clip["sequence_id"], condition, prompt_mode)
                    if key in existing_by_key:
                        continue
                    prompt = build_prompt(prompt_mode, action_labels=manifest["action_labels"])
                    result = host.generate_multi_image(prompt=prompt, images=images, mode="native")
                    parsed_label = (
                        parse_closed_set_label(result.response, action_labels=manifest["action_labels"])
                        if prompt_mode == "closed_set"
                        else None
                    )
                    record = {
                        "pipeline_version": INFERENCE_PIPELINE_VERSION,
                        "sequence_id": clip["sequence_id"],
                        "action": clip["action"],
                        "source_frame_indices": [
                            int(frame["source_frame_index"]) for frame in clip["frames"]
                        ],
                        "condition": condition,
                        "prompt_mode": prompt_mode,
                        "prompt": prompt,
                        "response": result.response,
                        "parsed_label": parsed_label,
                        "correct": None if parsed_label is None else parsed_label == clip["action"],
                        "host_model": result.host_model,
                    }
                    _append_jsonl(predictions_path, record)
                    all_records.append(record)
                    existing_by_key[key] = record
            finally:
                for image in images:
                    image.close()
    _write_json(output_root / "summary.json", summarize_predictions(all_records))
    del host
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return all_records


def build_prompt(prompt_mode: str, *, action_labels: Iterable[str]) -> str:
    if prompt_mode == "open_ended":
        return (
            "The images are evenly sampled video frames in chronological order. "
            "Describe the primary human action in one concise sentence. Focus on body motion and visible "
            "human-object interaction. Do not describe clothing, identity, or image rendering style."
        )
    if prompt_mode == "closed_set":
        labels = ", ".join(action_labels)
        return (
            "The images are evenly sampled video frames in chronological order. Choose the single best action "
            f"label from this list: {labels}. Return JSON only in the form "
            '{"label":"one_label_from_the_list"}.'
        )
    raise ValueError(f"Unsupported prompt mode: {prompt_mode}")


def parse_closed_set_label(response: str, *, action_labels: Iterable[str]) -> str | None:
    labels = tuple(str(label) for label in action_labels)
    normalized_to_label = {_normalize_label(label): label for label in labels}
    cleaned = response.strip().replace("```json", "").replace("```", "").strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("label"), str):
        return normalized_to_label.get(_normalize_label(payload["label"]))
    match = re.search(r"[\"']?label[\"']?\s*[:=]\s*[\"']?([a-zA-Z_ -]+)", cleaned, flags=re.I)
    if match:
        parsed = normalized_to_label.get(_normalize_label(match.group(1)))
        if parsed is not None:
            return parsed
    normalized_response = _normalize_label(cleaned)
    matches = [label for normalized, label in normalized_to_label.items() if normalized in normalized_response]
    return matches[0] if len(matches) == 1 else None


def summarize_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    total_closed = 0
    for record in records:
        if record.get("prompt_mode") != "closed_set":
            continue
        total_closed += 1
        grouped[record["condition"]].append(bool(record.get("correct")))
    by_condition = {
        condition: {
            "correct": int(sum(values)),
            "total": len(values),
            "accuracy": float(sum(values) / len(values)) if values else None,
        }
        for condition, values in grouped.items()
    }
    return {"closed_set_predictions": total_closed, "by_condition": by_condition}


def _prediction_cache_matches(record: dict[str, Any], *, clip: dict[str, Any]) -> bool:
    expected_indices = [int(frame["source_frame_index"]) for frame in clip["frames"]]
    return (
        record.get("pipeline_version") == INFERENCE_PIPELINE_VERSION
        and record.get("action") == clip["action"]
        and record.get("source_frame_indices") == expected_indices
        and record.get("condition") in CONDITIONS
        and record.get("prompt_mode") in PROMPT_MODES
    )


def render_report(config: dict[str, Any]) -> Path:
    output_root = Path(config["output_root"])
    manifest = _load_json(output_root / "manifest.json")
    report_run = _load_report_run(config, manifest=manifest)
    prediction_map = {
        (record["sequence_id"], record["condition"]): record
        for record in report_run["records"]
    }
    report_root = output_root / "report"
    assets_root = report_root / "assets"
    if report_root.exists():
        shutil.rmtree(report_root)
    assets_root.mkdir(parents=True)
    fps = float(config.get("video", {}).get("fps", 5.0))

    cards: list[dict[str, Any]] = []
    for clip in manifest["clips"]:
        clip_assets = assets_root / clip["sequence_id"]
        clip_assets.mkdir(parents=True)
        videos = {}
        posters = {}
        for condition in CONDITIONS:
            video_path = clip_assets / f"{condition}.webm"
            frame_paths = [Path(frame["condition_paths"][condition]) for frame in clip["frames"]]
            _encode_webm(frame_paths, video_path, fps=fps)
            videos[condition] = video_path.relative_to(report_root).as_posix()
            poster_path = clip_assets / f"{condition}.png"
            shutil.copy2(frame_paths[0], poster_path)
            posters[condition] = poster_path.relative_to(report_root).as_posix()
        cards.append({"clip": clip, "videos": videos, "posters": posters})

    html = _render_html(
        manifest=manifest,
        cards=cards,
        prediction_map=prediction_map,
        report_run=report_run,
    )
    (report_root / "index.html").write_text(html, encoding="utf-8")
    return report_root / "index.html"


def _load_report_run(
    config: dict[str, Any], *, manifest: dict[str, Any]
) -> dict[str, Any]:
    output_root = Path(config["output_root"])
    report_config = dict(config.get("report", {}))
    configured_path = report_config.get("predictions_path")
    if configured_path is None:
        return _load_legacy_report_run(output_root, manifest=manifest)

    predictions_path = Path(str(configured_path)).expanduser()
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Report predictions do not exist: {predictions_path}")
    model_key = str(report_config["model_key"])
    profile = str(report_config["profile"])
    prompt_version = int(report_config["prompt_version"])
    expected_keys = {
        (clip["sequence_id"], condition)
        for clip in manifest["clips"]
        for condition in CONDITIONS
    }
    selected = [
        record
        for record in _load_jsonl(predictions_path)
        if record.get("model_key") == model_key
        and record.get("profile") == profile
        and int(record.get("prompt_version", 1)) == prompt_version
        and (record.get("sequence_id"), record.get("condition")) in expected_keys
    ]
    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for record in selected:
        key = (str(record["sequence_id"]), str(record["condition"]))
        if key in records_by_key:
            raise ValueError(
                f"Duplicate report prediction for {key}: {predictions_path}"
            )
        payload = _parse_response_object(str(record.get("response", "")))
        records_by_key[key] = {
            **record,
            "evidence": str(payload.get("evidence", "")).strip(),
        }
    missing = sorted(expected_keys.difference(records_by_key))
    if missing:
        raise ValueError(
            f"Report run {model_key}/{profile}/v{prompt_version} is missing {len(missing)} predictions; "
            f"first missing key: {missing[0]}"
        )

    prompts = {}
    for condition in CONDITIONS:
        condition_prompts = {
            str(record.get("prompt", "")).strip()
            for record in records_by_key.values()
            if record["condition"] == condition
        }
        if len(condition_prompts) != 1:
            raise ValueError(
                f"Expected one prompt for {model_key}/{profile}/{condition}, found {len(condition_prompts)}"
            )
        prompts[condition] = condition_prompts.pop()
    model_names = {
        str(record.get("model_name", model_key)) for record in records_by_key.values()
    }
    backends = {
        str(record.get("backend", "unknown")) for record in records_by_key.values()
    }
    return {
        "model_key": model_key,
        "model_name": model_names.pop() if len(model_names) == 1 else model_key,
        "backend": backends.pop() if len(backends) == 1 else "mixed",
        "profile": profile,
        "profile_label": PROFILE_LABELS.get(profile, profile.replace("_", " ").title()),
        "prompt_version": prompt_version,
        "prompts": prompts,
        "fewshot_examples": _extract_fewshot_examples(prompts[CONDITIONS[0]]),
        "records": list(records_by_key.values()),
    }


def _load_legacy_report_run(
    output_root: Path, *, manifest: dict[str, Any]
) -> dict[str, Any]:
    predictions_path = output_root / "predictions.jsonl"
    predictions = _load_jsonl(predictions_path) if predictions_path.is_file() else []
    open_responses = {
        (record["sequence_id"], record["condition"]): str(record.get("response", ""))
        for record in predictions
        if record.get("prompt_mode") == "open_ended"
    }
    records = []
    for record in predictions:
        if record.get("prompt_mode") != "closed_set":
            continue
        key = (record["sequence_id"], record["condition"])
        records.append({**record, "evidence": open_responses.get(key, "")})
    prompt = next((str(record.get("prompt", "")) for record in records), "")
    model_names = {str(record.get("host_model", "unknown")) for record in records}
    return {
        "model_key": "legacy",
        "model_name": model_names.pop() if len(model_names) == 1 else "legacy VLM",
        "backend": "transformers",
        "profile": "baseline",
        "profile_label": "Baseline",
        "prompt_version": 1,
        "prompts": {condition: prompt for condition in CONDITIONS},
        "fewshot_examples": [],
        "records": records,
    }


def _parse_response_object(response: str) -> dict[str, Any]:
    cleaned = response.strip().replace("```json", "").replace("```", "").strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _extract_fewshot_examples(prompt: str) -> list[dict[str, str]]:
    examples = []
    pattern = re.compile(
        r'^- Observation: (?P<observation>.+?) Answer: \{"label":"(?P<label>[^"]+)"\}'
    )
    for line in prompt.splitlines():
        match = pattern.match(line.strip())
        if match:
            examples.append(match.groupdict())
    return examples


def _render_html(
    *,
    manifest: dict[str, Any],
    cards: list[dict[str, Any]],
    prediction_map: dict[tuple[str, str], dict[str, Any]],
    report_run: dict[str, Any],
) -> str:
    summary = summarize_predictions(
        [{**record, "prompt_mode": "closed_set"} for record in prediction_map.values()]
    )
    metric_items = "".join(
        "<div>"
        f"<dt>{escape(CONDITION_LABELS[condition])}</dt>"
        f"<dd>{metrics['correct']}/{metrics['total']} ({metrics['accuracy']:.1%})</dd>"
        "</div>"
        for condition in CONDITIONS
        if (metrics := summary["by_condition"].get(condition)) is not None
    )
    overall_correct = sum(
        bool(record.get("correct")) for record in prediction_map.values()
    )
    overall_total = len(prediction_map)
    overall_metric = (
        f"{overall_correct}/{overall_total} ({overall_correct / overall_total:.1%})"
        if overall_total
        else "Not run"
    )
    metric_items += (
        "<div><dt>Overall</dt>"
        f"<dd>{overall_metric}</dd></div>"
    )
    fewshot_examples = "".join(
        "<li><code>"
        f"{escape(example['label'])}</code><span>{escape(example['observation'])}</span></li>"
        for example in report_run["fewshot_examples"]
    )
    fewshot_panel = (
        '<details class="setup-details" open><summary>Few-shot examples '
        f'({len(report_run["fewshot_examples"])})</summary><ol class="fewshot-list">'
        f"{fewshot_examples}</ol></details>"
        if report_run["fewshot_examples"]
        else ""
    )
    prompt_panels = "".join(
        '<details class="prompt-details"><summary>'
        f"{escape(CONDITION_LABELS[condition])} prompt</summary><pre>{escape(report_run['prompts'][condition])}</pre>"
        "</details>"
        for condition in CONDITIONS
    )
    selected_actions = sorted({card["clip"]["action"] for card in cards})
    action_options = "".join(
        f'<option value="{escape(action)}">{escape(action.replace("_", " "))}</option>'
        for action in selected_actions
    )
    sections = []
    for card in cards:
        clip = card["clip"]
        sequence_id = clip["sequence_id"]
        media = "".join(
            "<figure>"
            f'<video controls loop muted playsinline preload="none" poster="{escape(card["posters"][condition])}" '
            f'data-sync-group="{escape(sequence_id)}">'
            f'<source src="{escape(card["videos"][condition])}" type="video/webm">'
            "</video>"
            f"<figcaption>{escape(CONDITION_LABELS[condition])}</figcaption>"
            "</figure>"
            for condition in CONDITIONS
        )
        rows = []
        for condition in CONDITIONS:
            record = prediction_map.get((sequence_id, condition), {})
            parsed_label = record.get("parsed_label")
            correct = record.get("correct")
            status = (
                "unparsed"
                if parsed_label is None
                else ("correct" if correct else "incorrect")
            )
            status_label = "Unparsed" if status == "unparsed" else status.title()
            elapsed_seconds = record.get("elapsed_seconds")
            latency = (
                "-" if elapsed_seconds is None else f"{float(elapsed_seconds):.2f}s"
            )
            rows.append(
                f'<tr data-status="{status}">'
                f"<th>{escape(CONDITION_LABELS[condition])}</th>"
                f'<td><span class="result-status">{escape(status_label)}</span><code>{escape(str(parsed_label or "Not run"))}</code></td>'
                f"<td>{escape(str(record.get('evidence') or 'No final evidence returned.'))}</td>"
                f"<td>{escape(latency)}</td>"
                "</tr>"
            )
        sections.append(
            f'<section data-action="{escape(clip["action"])}">'
            "<header>"
            f"<div><h2>{escape(clip['action'].replace('_', ' '))}</h2>"
            f"<p>Sequence {escape(sequence_id)} · viewpoint {escape(str(clip['viewpoint']))}</p></div>"
            f'<button type="button" data-play-group="{escape(sequence_id)}">Play together</button>'
            "</header>"
            f'<div class="media-grid">{media}</div>'
            "<table><thead><tr><th>Input</th><th>Prediction</th><th>Final evidence</th><th>Latency</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
            "</section>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Penn Action MHR mesh VLM demo</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f5f2;color:#17201d;font-family:system-ui,sans-serif;line-height:1.45}}
main{{max-width:1500px;margin:auto;padding:28px}}h1{{font-size:2rem;margin:0 0 6px}}h2{{font-size:1.2rem;margin:0;text-transform:capitalize}}code{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace}}
.lede{{color:#56615c;margin:0}}.run-meta{{display:flex;flex-wrap:wrap;gap:8px 20px;margin:18px 0;color:#33433c}}.run-meta strong{{color:#17201d}}
.metrics{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:18px;margin:20px 0 28px}}.metrics div{{border-left:4px solid #257d61;padding:5px 12px}}.metrics dt{{color:#596760;font-size:.85rem}}.metrics dd{{font-size:1.25rem;font-weight:700;margin:3px 0 0}}
.setup-band{{border-block:1px solid #c8d0cb;padding:8px 0 18px}}details{{border-top:1px solid #d9dfdb}}summary{{cursor:pointer;font-weight:650;padding:12px 2px}}.fewshot-list{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 24px;margin:0;padding:0 0 8px;list-style:none}}.fewshot-list li{{display:grid;grid-template-columns:150px 1fr;gap:10px;border-left:3px solid #d7a72d;padding:7px 10px}}.fewshot-list code{{font-weight:700;color:#755500}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;margin:0 0 14px;padding:14px;background:#e7ece8;border:1px solid #cbd4ce;font-size:.82rem;line-height:1.55}}
.toolbar{{display:flex;align-items:center;gap:12px;margin:22px 0 4px;padding:12px 0;border-bottom:1px solid #c8d0cb}}select,button{{font:inherit;color:#17201d;background:#fff;border:1px solid #9eaaa3;border-radius:6px;padding:8px 11px}}button{{cursor:pointer}}button:hover{{border-color:#257d61}}button:disabled{{cursor:wait;opacity:.7}}
section[data-action]{{padding:24px 0;border-bottom:1px solid #c8d0cb}}section>header{{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:14px}}header p,figcaption{{color:#64716a;margin:4px 0 0}}.media-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}}figure{{margin:0}}video{{display:block;width:100%;aspect-ratio:4/3;background:#090b0a;object-fit:contain;border:1px solid #aeb8b2}}
table{{width:100%;border-collapse:collapse;margin-top:18px;background:#fff}}th,td{{padding:10px;text-align:left;vertical-align:top;border:1px solid #cbd3ce}}th{{background:#e8ece9}}td code{{display:block;margin-top:4px;font-weight:700}}.result-status{{font-size:.78rem;font-weight:700;text-transform:uppercase}}tr[data-status="correct"] .result-status{{color:#19704f}}tr[data-status="incorrect"] .result-status{{color:#b33c35}}tr[data-status="unparsed"] .result-status{{color:#8a6510}}
@media(max-width:900px){{main{{padding:16px}}.metrics{{grid-template-columns:repeat(2,minmax(0,1fr))}}.fewshot-list{{grid-template-columns:1fr}}.fewshot-list li{{grid-template-columns:1fr;gap:3px}}.media-grid{{grid-template-columns:1fr}}section>header{{align-items:flex-start;flex-direction:column}}table{{display:block;overflow-x:auto}}}}
</style></head><body><main>
<h1>Penn Action motion understanding demo</h1><p class="lede">Selected VLM setup over original RGB, shaded MHR overlay, and shaded MHR-only inputs.</p>
<div class="run-meta"><span><strong>Model</strong> {escape(report_run["model_name"])}</span><span><strong>Setup</strong> {escape(report_run["profile_label"])}</span><span><strong>Backend</strong> {escape(report_run["backend"])}</span><span><strong>Frames</strong> 16 per clip</span></div>
<dl class="metrics">{metric_items}</dl>
<div class="setup-band">{fewshot_panel}<details class="setup-details" open><summary>Exact prompts by input condition</summary>{prompt_panels}</details></div>
<div class="toolbar"><label for="action-filter">Action</label><select id="action-filter"><option value="all">All actions</option>{action_options}</select></div>
{"".join(sections)}
</main><script>
const filter=document.getElementById('action-filter');
filter.addEventListener('change',()=>{{document.querySelectorAll('section[data-action]').forEach(section=>{{section.hidden=filter.value!=='all'&&section.dataset.action!==filter.value;}});}});
function waitUntilPlayable(video){{if(video.readyState>=2)return Promise.resolve();return new Promise((resolve,reject)=>{{const cleanup=()=>{{video.removeEventListener('loadeddata',onReady);video.removeEventListener('error',onError);}};const onReady=()=>{{cleanup();resolve();}};const onError=()=>{{cleanup();reject(video.error||new Error('Video failed to load'));}};video.addEventListener('loadeddata',onReady);video.addEventListener('error',onError);video.preload='auto';video.load();}});}}
document.querySelectorAll('button[data-play-group]').forEach(button=>{{button.addEventListener('click',async()=>{{const videos=[...document.querySelectorAll(`video[data-sync-group="${{button.dataset.playGroup}}"]`)];const shouldPlay=videos.some(video=>video.paused);if(!shouldPlay){{videos.forEach(video=>video.pause());button.textContent='Play together';return;}}button.disabled=true;button.textContent='Loading...';try{{await Promise.all(videos.map(waitUntilPlayable));const startTime=videos[0].currentTime;videos.forEach(video=>{{video.currentTime=startTime;}});await Promise.all(videos.map(video=>video.play()));button.textContent='Pause together';}}catch(error){{videos.forEach(video=>video.pause());console.error('Unable to play synchronized videos',error);button.textContent='Playback failed';setTimeout(()=>{{button.textContent='Play together';}},1500);}}finally{{button.disabled=false;}}}});}});
</script></body></html>"""


def _encode_webm(frame_paths: list[Path], output_path: Path, *, fps: float) -> None:
    if not frame_paths:
        raise ValueError(f"Cannot encode empty video: {output_path}")
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"Unable to read video frame: {frame_paths[0]}")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"VP90"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create VP9 WebM: {output_path}")
    try:
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (height, width):
                raise ValueError(f"Invalid video frame: {frame_path}")
            writer.write(frame)
    finally:
        writer.release()


def _frame_cache_matches(metadata: dict[str, Any], *, source_frame_index: int) -> bool:
    return (
        metadata.get("pipeline_version") == PREPARE_PIPELINE_VERSION
        and metadata.get("source_frame_index") == source_frame_index
    )


def _set_current_cuda_device(device: str) -> None:
    normalized = device.strip().lower()
    if not normalized.startswith("cuda"):
        return
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
    if normalized == "cuda":
        index = 0
    elif normalized.startswith("cuda:") and normalized.removeprefix("cuda:").isdigit():
        index = int(normalized.removeprefix("cuda:"))
    else:
        raise ValueError(f"Unsupported CUDA device: {device}")
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable; found {torch.cuda.device_count()} devices")
    torch.cuda.set_device(index)


def _pad_bbox(bbox: np.ndarray, *, image_size: tuple[int, int], fraction: float) -> np.ndarray:
    if fraction < 0.0:
        raise ValueError(f"bbox padding fraction must be non-negative, got {fraction}")
    width, height = image_size
    x1, y1, x2, y2 = np.asarray(bbox, dtype=np.float32).reshape(4)
    pad_x = (x2 - x1) * fraction
    pad_y = (y2 - y1) * fraction
    return np.array(
        [
            max(0.0, x1 - pad_x),
            max(0.0, y1 - pad_y),
            min(float(width), x2 + pad_x),
            min(float(height), y2 + pad_y),
        ],
        dtype=np.float32,
    )


def _intrinsic_from_detection(detection, *, image_size: tuple[int, int]) -> np.ndarray:
    focal = np.asarray(detection.focal_length, dtype=np.float32).reshape(-1)
    if focal.size == 0:
        raise ValueError("SAM-3D-Body detection did not provide focal length")
    fx = float(focal[0])
    fy = float(focal[-1])
    width, height = image_size
    return np.array([[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _world_vertices(pose_arrays: dict[str, np.ndarray]) -> list[np.ndarray]:
    vertices = np.asarray(pose_arrays["pred_vertices"], dtype=np.float32)
    translations = np.asarray(pose_arrays["pred_cam_t"], dtype=np.float32).reshape(vertices.shape[0], -1)
    if translations.shape[1] < 3:
        raise ValueError(f"pred_cam_t must provide xyz translation, got {translations.shape}")
    return [vertices[index] + translations[index, :3][None, :] for index in range(vertices.shape[0])]


def _mesh_render_config(payload: dict[str, Any]) -> MeshRgbRenderConfig:
    return MeshRgbRenderConfig(
        znear=float(payload.get("znear", 0.05)),
        zfar=float(payload.get("zfar", 50.0)),
        base_color=tuple(float(value) for value in payload.get("base_color", (0.62, 0.65, 0.68, 1.0))),
        ambient_light=tuple(float(value) for value in payload.get("ambient_light", (0.35, 0.35, 0.35))),
        directional_light_intensity=float(payload.get("directional_light_intensity", 2.5)),
    )


def _normalize_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _save_rgb(path: Path, image: np.ndarray) -> None:
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    temporary.replace(path)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected JSON object at {path}:{line_number}")
        records.append(payload)
    return records


def run(args: argparse.Namespace) -> int:
    config = resolve_config(load_config(args.config), args)
    output_root = Path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    if args.stage in {"prepare", "all"}:
        prepare_demo(config, args)
    if args.stage in {"infer", "all"}:
        run_inference(config, args)
    if args.stage in {"report", "all"}:
        report_path = render_report(config)
        print(json.dumps({"report": str(report_path), "output_root": str(output_root)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
