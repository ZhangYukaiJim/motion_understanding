from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import sys
import time
from html import escape
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_SRC_ROOT = REPO_ROOT / "data_preprocessing" / "src"
SRC_ROOT = REPO_ROOT / "src"
for candidate in (PREPROCESSING_SRC_ROOT, SRC_ROOT, Path(__file__).resolve().parent):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from preprocessing.datasets.ntu_rgbd import (  # noqa: E402
    NTU60_CLASSES,
    OFFICIAL_MISSING_SKELETONS_PATH,
    NTURGBDDataset,
    NTUSequence,
    action_ids_for_split,
    load_official_missing_skeleton_ids,
)
from preprocessing.detectors.sam3d_body import SAM3DBodyWrapper  # noqa: E402
from preprocessing.rendering import (  # noqa: E402
    DrActionRenderConfig,
    MeshRgbRenderer,
    SkeletonLLMDrActionAdapter,
    composite_mesh_rgba,
    extract_mhr_faces,
)
from run_penn_action_mesh_demo import (  # noqa: E402
    _encode_webm,
    _extract_fewshot_examples,
    _intrinsic_from_detection,
    _load_json,
    _load_jsonl,
    _mesh_render_config,
    _parse_response_object,
    _save_rgb,
    _set_current_cuda_device,
    _world_vertices,
    _write_json,
    _write_jsonl,
    parse_closed_set_label,
    summarize_predictions,
)
from run_penn_action_vlm_sweep import OllamaRunner  # noqa: E402


CONDITIONS = ("rgb", "mesh_overlay", "mesh_only", "draction")
CONDITION_LABELS = {
    "rgb": "Original RGB",
    "mesh_overlay": "Shaded MHR mesh with RGB background",
    "mesh_only": "Shaded MHR mesh only",
    "draction": "DrAction render from official 3D skeleton",
}
PREPARE_PIPELINE_VERSION = "ntu60_mhr_draction_v1"
INFERENCE_PIPELINE_VERSION = "ntu60_qwen_cot_fewshot_v1"

CONDITION_CONTEXT = {
    "rgb": (
        "These are original RGB frames from NTU RGB+D. Use body motion, visible objects, "
        "contact, and scene context."
    ),
    "mesh_overlay": (
        "The people have been replaced by neutral-gray shaded 3D human meshes aligned to the "
        "original RGB frames. The surrounding RGB background and visible objects are real scene "
        "evidence. Treat each gray mesh as a person performing the action."
    ),
    "mesh_only": (
        "Only neutral-gray shaded 3D human meshes are shown on black. The background and all "
        "manipulated objects were intentionally removed. Infer the action from posture, temporal "
        "motion, and interactions between people; an invisible object may still be involved."
    ),
    "draction": (
        "These are abstract motion-aware pseudo-images generated from the official NTU 3D skeleton "
        "by the released pretrained SkeletonLLM DrAction renderer. Colors and intensities encode "
        "joint position, depth, and motion saliency rather than clothing or real object appearance. "
        "Infer the action from the full rendered kinematics."
    ),
}

DISCRIMINATION_GUIDE = (
    "Use the full temporal trajectory and first determine whether one or two people are involved. "
    "Distinguish brushing hair from reaching toward clothing; clapping from tearing paper by hand "
    "separation and repetition; picking up from falling by whether the body recovers; sneezing or "
    "coughing from nausea or vomiting by head, torso, and hand motion; and pushing or touching a "
    "pocket from walking towards or apart by contact location and relative motion between people."
)

FEWSHOT_EXAMPLES = """Reference examples:
- Observation: one hand repeatedly moves around the side or top of the head while the torso stays upright. Answer: {"label":"brush hair"}
- Observation: the body bends down, a hand reaches near the floor, and the person rises again. Answer: {"label":"pick up"}
- Observation: both hands repeatedly meet in front of the torso and separate. Answer: {"label":"clapping"}
- Observation: the person bends toward one foot and both hands work around the shoe area. Answer: {"label":"put on shoe"}
- Observation: the torso collapses toward the floor and does not immediately return upright. Answer: {"label":"falling down"}
- Observation: one person extends the arms into another person's upper body and moves them away. Answer: {"label":"pushing someone"}
- Observation: two people approach until their distance becomes small. Answer: {"label":"walking towards each other"}
- Observation: two people begin close together and increase their separation while walking. Answer: {"label":"walking apart from each other"}"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and evaluate an NTU RGB+D MHR and DrAction VLM demo."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/eval/ntu_rgbd_demo.yaml",
    )
    parser.add_argument(
        "--stage",
        choices=("prepare", "merge-prepare", "infer", "benchmark", "report", "all"),
        default="all",
    )
    parser.add_argument("--samples-per-class", type=int, default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--mesh-device", default=None)
    parser.add_argument("--draction-device", default=None)
    parser.add_argument("--ollama-base-url", default=None)
    parser.add_argument("--condition", action="append", choices=CONDITIONS, default=None)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def load_config(path: Path) -> dict[str, Any]:
    config_path = path.expanduser().resolve()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"NTU demo config must be a mapping: {config_path}")
    payload["_config_path"] = str(config_path)
    return payload


def resolve_config(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    resolved = dict(config)
    for key in (
        "rgb_root",
        "skeleton_root",
        "output_root",
        "checkpoint_root",
        "skeletonllm_root",
        "draction_weights",
    ):
        resolved[key] = str(Path(config[key]).expanduser().resolve())
    split = str(config.get("split", "ntu60_48_cs"))
    resolved["split"] = split
    resolved["action_ids"] = [int(value) for value in config.get("action_ids", action_ids_for_split(split))]
    conditions = [
        str(value)
        for value in (getattr(args, "condition", None) or config.get("conditions", CONDITIONS))
    ]
    unknown_conditions = sorted(set(conditions).difference(CONDITIONS))
    if unknown_conditions:
        raise ValueError(f"Unknown NTU input conditions: {unknown_conditions}")
    if not conditions or len(conditions) != len(set(conditions)):
        raise ValueError("conditions must contain unique supported NTU input conditions")
    resolved["conditions"] = conditions
    resolved["samples_per_class"] = int(
        config.get("samples_per_class", 2)
        if args.samples_per_class is None
        else args.samples_per_class
    )
    if resolved["samples_per_class"] < 0:
        raise ValueError("samples_per_class must be non-negative; 0 means all")
    if args.mesh_device is not None:
        resolved["mesh_device"] = args.mesh_device
    if args.draction_device is not None:
        resolved["draction_device"] = args.draction_device
    resolved["model"] = dict(config["model"])
    if args.ollama_base_url is not None:
        resolved["model"]["base_url"] = args.ollama_base_url
    if args.shard_count < 1:
        raise ValueError("shard_count must be positive")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard_index must satisfy 0 <= shard_index < shard_count")
    return resolved


def prepare_demo(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(config["output_root"])
    artifacts_root = output_root / "artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)
    mesh_device = str(config.get("mesh_device", "cuda:0"))
    _set_current_cuda_device(mesh_device)

    dataset = NTURGBDDataset(
        rgb_root=config["rgb_root"],
        skeleton_root=config["skeleton_root"],
    )
    selected_sequences = dataset.select_sequences(
        action_ids=config["action_ids"],
        split=str(config.get("protocol_split", "test")),
        samples_per_class=int(config["samples_per_class"]),
    )
    if args.max_clips is not None:
        selected_sequences = selected_sequences[: args.max_clips]
    valid_sequences, excluded_clips = _exclude_official_missing_skeletons(
        selected_sequences
    )
    sequences = _select_prepare_shard(
        valid_sequences,
        artifacts_root=artifacts_root,
        conditions=config["conditions"],
        overwrite=args.overwrite,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
    )
    if not sequences:
        raise ValueError(
            f"No paired NTU clips selected for shard {args.shard_index}/{args.shard_count}"
        )

    detector = None
    faces = None
    if set(config["conditions"]) != {"draction"}:
        detector = SAM3DBodyWrapper(
            config["checkpoint_root"],
            repo_root=REPO_ROOT,
            device=mesh_device,
            detector_name="none",
            bbox_thr=0.0,
            nms_thr=1.0,
            use_mask=False,
        )
        faces = extract_mhr_faces(detector._load_estimator())
    draction_config = dict(config.get("draction", {}))
    draction = SkeletonLLMDrActionAdapter(
        skeletonllm_root=config["skeletonllm_root"],
        weights_path=config["draction_weights"],
        device=str(config.get("draction_device", "cuda:1")),
        config=DrActionRenderConfig(
            render_frames=int(draction_config.get("render_frames", 12)),
            render_size=int(draction_config.get("render_size", 448)),
            fov_degrees=float(draction_config.get("fov_degrees", 60.0)),
            sample_seed=int(draction_config.get("sample_seed", 0)),
        ),
    )

    clips = []
    for sequence in tqdm(sequences, desc="NTU clips", unit="clip"):
        clips.append(
            _prepare_sequence(
                sequence,
                artifacts_root=artifacts_root,
                detector=detector,
                faces=faces,
                draction=draction,
                bbox_padding_fraction=float(config.get("bbox_padding_fraction", 0.08)),
                mesh_config=dict(config.get("mesh", {})),
                conditions=config["conditions"],
                overwrite=args.overwrite,
            )
        )

    manifest = {
        "name": config.get("name", "ntu_rgbd_demo"),
        "dataset": "NTU RGB+D 60",
        "split": config["split"],
        "protocol_split": str(config.get("protocol_split", "test")),
        "config_path": config["_config_path"],
        "conditions": list(config["conditions"]),
        "action_ids": list(config["action_ids"]),
        "action_labels": [NTU60_CLASSES[index - 1] for index in config["action_ids"]],
        "samples_per_class": int(config["samples_per_class"]),
        "selected_clips_before_exclusions": len(selected_sequences),
        "total_clips": len(valid_sequences),
        "excluded_clips": excluded_clips,
        "exclusion_policy": {
            "reason": "official_missing_or_incomplete_skeleton",
            "source": "NTU RGB+D official missing-skeleton list",
            "source_path": str(OFFICIAL_MISSING_SKELETONS_PATH.resolve()),
            "count": len(excluded_clips),
            "applied_to_all_conditions": True,
        },
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "prepare_pipeline_version": PREPARE_PIPELINE_VERSION,
        "draction": {
            "repository": config["skeletonllm_root"],
            "weights": config["draction_weights"],
            "weight_name": draction.weight_name,
            "full_model_checkpoint_available": False,
        },
        "clips": clips,
    }
    _write_json(
        _prepare_manifest_path(
            output_root,
            shard_count=args.shard_count,
            shard_index=args.shard_index,
        ),
        manifest,
    )
    return manifest


def merge_prepare_manifests(config: dict[str, Any]) -> dict[str, Any]:
    output_root = Path(config["output_root"])
    shard_paths = sorted(output_root.glob("manifest.prepare-shard-*-of-*.json"))
    if not shard_paths:
        raise FileNotFoundError(f"No sharded NTU prepare manifests found under {output_root}")
    shards = [_load_json(path) for path in shard_paths]
    shard_counts = {int(shard.get("shard_count", 0)) for shard in shards}
    if len(shard_counts) != 1:
        raise ValueError(f"Prepare manifests disagree on shard_count: {sorted(shard_counts)}")
    shard_count = shard_counts.pop()
    indices = {int(shard.get("shard_index", -1)) for shard in shards}
    expected_indices = set(range(shard_count))
    if len(shards) != shard_count or indices != expected_indices:
        raise ValueError(
            f"Expected prepare shards {sorted(expected_indices)}, found {sorted(indices)}"
        )

    invariant_keys = (
        "name",
        "dataset",
        "split",
        "protocol_split",
        "conditions",
        "action_ids",
        "action_labels",
        "samples_per_class",
        "selected_clips_before_exclusions",
        "total_clips",
        "excluded_clips",
        "exclusion_policy",
        "prepare_pipeline_version",
        "draction",
    )
    reference = shards[0]
    for shard in shards[1:]:
        mismatched = [key for key in invariant_keys if shard.get(key) != reference.get(key)]
        if mismatched:
            raise ValueError(f"Prepare manifests disagree on: {mismatched}")

    clips = [clip for shard in shards for clip in shard.get("clips", [])]
    sequence_ids = [str(clip["sequence_id"]) for clip in clips]
    if len(sequence_ids) != len(set(sequence_ids)):
        raise ValueError("Prepare manifests contain duplicate NTU sequence ids")
    excluded_clips = list(reference.get("excluded_clips", []))
    excluded_ids = [str(clip["sequence_id"]) for clip in excluded_clips]
    if len(excluded_ids) != len(set(excluded_ids)):
        raise ValueError("Prepare manifests contain duplicate excluded NTU sequence ids")
    overlap = sorted(set(sequence_ids).intersection(excluded_ids))
    if overlap:
        raise ValueError(f"Prepared and excluded NTU sequence ids overlap: {overlap[0]}")
    expected_total = int(reference["total_clips"])
    if len(clips) != expected_total:
        raise ValueError(f"Expected {expected_total} prepared clips, found {len(clips)}")
    selected_total = int(reference.get("selected_clips_before_exclusions", expected_total))
    if expected_total + len(excluded_clips) != selected_total:
        raise ValueError(
            "Prepared/excluded NTU counts do not match original selection: "
            f"prepared={expected_total}, excluded={len(excluded_clips)}, selected={selected_total}"
        )

    merged = {
        key: value
        for key, value in reference.items()
        if key not in {"shard_count", "shard_index", "clips"}
    }
    merged["prepare_shards"] = shard_count
    merged["clips"] = sorted(
        clips,
        key=lambda clip: (int(clip["action_id"]), str(clip["sequence_id"])),
    )
    _write_json(output_root / "manifest.json", merged)
    return merged


def _prepare_sequence(
    sequence: NTUSequence,
    *,
    artifacts_root: Path,
    detector: SAM3DBodyWrapper | None,
    faces: np.ndarray | None,
    draction: SkeletonLLMDrActionAdapter,
    bbox_padding_fraction: float,
    mesh_config: dict[str, Any],
    conditions: Sequence[str],
    overwrite: bool,
) -> dict[str, Any]:
    clip_dir = artifacts_root / f"A{sequence.ids.action:03d}" / sequence.sequence_id
    cache_path = clip_dir / "clip.json"
    if not overwrite and cache_path.is_file():
        cached = _load_json(cache_path)
        if _clip_cache_matches(cached, conditions=conditions):
            return cached

    if set(conditions) == {"draction"}:
        return _prepare_draction_sequence(sequence, clip_dir=clip_dir, draction=draction)
    if detector is None or faces is None:
        raise ValueError("MHR preparation requires a detector and mesh topology")

    draction_rgb, frame_indices, draction_report = draction.render(sequence.skeleton_path)
    skeleton = sequence.load_skeleton()
    capture = cv2.VideoCapture(str(sequence.rgb_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open NTU RGB video: {sequence.rgb_path}")
    video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0 or video_frames <= 0:
        capture.release()
        raise RuntimeError(f"Invalid NTU RGB metadata for {sequence.rgb_path}")
    if max(frame_indices) >= min(video_frames, skeleton.num_frames):
        capture.release()
        raise ValueError(
            f"NTU frame mismatch for {sequence.sequence_id}: video={video_frames}, "
            f"skeleton={skeleton.num_frames}, sampled={max(frame_indices)}"
        )

    frame_records = []
    renderer: MeshRgbRenderer | None = None
    try:
        for sample_index, source_index in enumerate(frame_indices):
            frame_dir = clip_dir / "frames" / f"{sample_index:03d}"
            frame_dir.mkdir(parents=True, exist_ok=True)
            frame_rgb = _read_video_frame(capture, source_index)
            boxes = skeleton.bboxes_xyxy(
                source_index,
                image_size=(width, height),
                padding_fraction=bbox_padding_fraction,
            )
            condition_arrays = {}
            pose_arrays: dict[str, np.ndarray] = {}
            intrinsic: np.ndarray | None = None
            mhr_status = "ok"
            if len(boxes) == 0:
                mhr_status = "missing_no_tracked_color_joints"
                if "mesh_overlay" in conditions:
                    condition_arrays["mesh_overlay"] = frame_rgb
                if "mesh_only" in conditions:
                    condition_arrays["mesh_only"] = np.zeros_like(frame_rgb)
            else:
                detections = detector.process_image(frame_rgb, bboxes_xyxy=boxes)
                if len(detections) != len(boxes):
                    raise RuntimeError(
                        f"Expected {len(boxes)} MHR results for {sequence.sequence_id} "
                        f"frame {source_index}, got {len(detections)}"
                    )
                pose_arrays = detector.stack_pose_arrays(detections)
                intrinsic = _intrinsic_from_detection(
                    detections[0], image_size=(width, height)
                )
                if renderer is None:
                    renderer = MeshRgbRenderer(
                        faces=faces,
                        image_size=(width, height),
                        intrinsic=intrinsic,
                        config=_mesh_render_config(mesh_config),
                    )
                mesh_rgba = renderer.render_rgba(
                    _world_vertices(pose_arrays),
                    intrinsic=intrinsic,
                )
                if "mesh_overlay" in conditions:
                    condition_arrays["mesh_overlay"] = composite_mesh_rgba(
                        mesh_rgba, frame_rgb
                    )
                if "mesh_only" in conditions:
                    condition_arrays["mesh_only"] = composite_mesh_rgba(
                        mesh_rgba, np.zeros_like(frame_rgb)
                    )
            if "rgb" in conditions:
                condition_arrays["rgb"] = frame_rgb
            if "draction" in conditions:
                condition_arrays["draction"] = draction_rgb[sample_index]
            for condition in conditions:
                array = condition_arrays[condition]
                _save_rgb(frame_dir / f"{condition}.png", array)
            np.savez_compressed(frame_dir / "mhr_pose.npz", **pose_arrays)
            metadata = {
                "sample_index": sample_index,
                "source_frame_index": source_index,
                "bbox_xyxy": boxes.astype(float).tolist(),
                "intrinsic": None if intrinsic is None else intrinsic.astype(float).tolist(),
                "mhr_status": mhr_status,
                "condition_paths": {
                    condition: str((frame_dir / f"{condition}.png").resolve())
                    for condition in conditions
                },
                "pose_path": str((frame_dir / "mhr_pose.npz").resolve()),
            }
            _write_json(frame_dir / "metadata.json", metadata)
            frame_records.append(metadata)
    finally:
        capture.release()
        if renderer is not None:
            renderer.close()

    clip = {
        "pipeline_version": PREPARE_PIPELINE_VERSION,
        "conditions": list(conditions),
        "sequence_id": sequence.sequence_id,
        "action_id": sequence.ids.action,
        "action": sequence.action,
        "split": sequence.split,
        "viewpoint": sequence.viewpoint,
        "subject": sequence.ids.subject,
        "setup": sequence.ids.setup,
        "repeat": sequence.ids.repeat,
        "rgb_path": str(sequence.rgb_path),
        "skeleton_path": str(sequence.skeleton_path),
        "video_frames": video_frames,
        "skeleton_frames": skeleton.num_frames,
        "image_size": [width, height],
        "frame_indices": list(frame_indices),
        "draction_report": draction_report,
        "frames": frame_records,
    }
    _write_json(cache_path, clip)
    return clip


def _prepare_draction_sequence(
    sequence: NTUSequence, *, clip_dir: Path, draction: SkeletonLLMDrActionAdapter
) -> dict[str, Any]:
    rgb, indices, report = draction.render(sequence.skeleton_path)
    frames = []
    for sample_index, source_index in enumerate(indices):
        path = clip_dir / "frames" / f"{sample_index:03d}" / "draction.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        _save_rgb(path, rgb[sample_index])
        frames.append({
            "sample_index": sample_index,
            "source_frame_index": source_index,
            "condition_paths": {"draction": str(path.resolve())},
        })
    clip = {
        "pipeline_version": PREPARE_PIPELINE_VERSION,
        "conditions": ["draction"],
        "sequence_id": sequence.sequence_id,
        "action_id": sequence.ids.action,
        "action": sequence.action,
        "split": sequence.split,
        "viewpoint": sequence.viewpoint,
        "subject": sequence.ids.subject,
        "setup": sequence.ids.setup,
        "repeat": sequence.ids.repeat,
        "rgb_path": str(sequence.rgb_path),
        "skeleton_path": str(sequence.skeleton_path),
        "frame_indices": list(indices),
        "draction_report": report,
        "frames": frames,
    }
    _write_json(clip_dir / "clip.json", clip)
    return clip


def run_inference(config: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    output_root = Path(config["output_root"])
    manifest = _load_json(output_root / "manifest.json")
    conditions = tuple(config.get("conditions", _manifest_conditions(manifest)))
    if not set(conditions).issubset(_manifest_conditions(manifest)):
        raise ValueError("Requested inference conditions are absent from the prepare manifest")
    predictions_path = _predictions_path(
        output_root,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
    )
    existing = (
        []
        if args.overwrite or not predictions_path.is_file()
        else _load_jsonl(predictions_path)
    )
    if args.overwrite:
        _write_jsonl(predictions_path, [])
    cached = {} if args.overwrite else _load_prediction_map(output_root, manifest=manifest)
    completed = set(cached)

    runner = OllamaRunner(dict(config["model"]))
    records = list(existing)
    try:
        shard_clips = _select_shard_items(
            manifest["clips"], shard_count=args.shard_count, shard_index=args.shard_index
        )
        jobs = [
            (clip, condition)
            for clip in shard_clips
            for condition in conditions
            if (clip["sequence_id"], condition) not in completed
        ]
        for clip, condition in tqdm(jobs, desc="NTU Qwen", unit="prediction"):
            image_paths = [Path(frame["condition_paths"][condition]) for frame in clip["frames"]]
            prompt = build_prompt(condition=condition, action_labels=manifest["action_labels"])
            started = time.perf_counter()
            response, thinking = runner.generate(
                prompt=prompt,
                image_paths=image_paths,
                reasoning=True,
            )
            parsed_label = parse_closed_set_label(
                response,
                action_labels=manifest["action_labels"],
            )
            initial_response = None
            if parsed_label is None:
                initial_response = response
                response, _ = runner.generate(
                    prompt=prompt,
                    image_paths=image_paths,
                    reasoning=False,
                )
                parsed_label = parse_closed_set_label(
                    response,
                    action_labels=manifest["action_labels"],
                )
            payload = _parse_response_object(response)
            record = {
                "pipeline_version": INFERENCE_PIPELINE_VERSION,
                "model_key": "qwen3_8_27b",
                "model_name": runner.model_name,
                "backend": "ollama",
                "profile": "cot_fewshot",
                "prompt_version": 1,
                "generation_config": dict(config["model"]),
                "sequence_id": clip["sequence_id"],
                "action_id": clip["action_id"],
                "action": clip["action"],
                "condition": condition,
                "source_frame_indices": clip["frame_indices"],
                "prompt": prompt,
                "response": response,
                "initial_unparsed_response": initial_response,
                "thinking": thinking,
                "evidence": str(payload.get("evidence", "")).strip(),
                "parsed_label": parsed_label,
                "correct": parsed_label == clip["action"] if parsed_label is not None else False,
                "elapsed_seconds": time.perf_counter() - started,
                "shard_count": args.shard_count,
                "shard_index": args.shard_index,
            }
            with predictions_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")
            records.append(record)
    finally:
        runner.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summary_path = (
        output_root / "summary.json"
        if args.shard_count == 1
        else output_root / f"summary.shard-{args.shard_index:03d}-of-{args.shard_count:03d}.json"
    )
    _write_json(summary_path, summarize_predictions(_as_closed_set(records)))
    return records


def build_prompt(
    *, condition: str, action_labels: Sequence[str], fewshot: bool = True, cot: bool = True
) -> str:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown NTU input condition: {condition}")
    labels = "\n".join(f"- {label}" for label in action_labels)
    return (
        "The images are evenly sampled video frames in chronological order. "
        + CONDITION_CONTEXT[condition]
        + " "
        + DISCRIMINATION_GUIDE
        + " "
        + (FEWSHOT_EXAMPLES if fewshot else "")
        + "\nChoose the single best action label from this list:\n"
        + labels
        + ("\nAnalyze step by step internally about the number of people, body orientation, motion over "
        "time, interaction location, and the closest competing labels. Do not reveal the intermediate "
        "reasoning. " if cot else "\nClassify directly without step-by-step reasoning. ")
        + "Return only a final JSON object in the form "
        '{"label":"one exact label from the list","evidence":"one short sentence"}.'
    )


def _load_prediction_map(
    output_root: Path, *, manifest: dict[str, Any]
) -> dict[tuple[str, str], dict[str, Any]]:
    conditions = _manifest_conditions(manifest)
    clips_by_id = {clip["sequence_id"]: clip for clip in manifest["clips"]}
    prompts = {
        condition: build_prompt(condition=condition, action_labels=manifest["action_labels"])
        for condition in conditions
    }
    result = {}
    paths = sorted(output_root.glob("predictions*.jsonl"))
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            # A live writer may not have finished its last JSONL record yet.
            records = [json.loads(line) for line in handle if line.endswith("\n") and line.strip()]
        for record in records:
            sequence_id = record.get("sequence_id")
            condition = record.get("condition")
            clip = clips_by_id.get(sequence_id)
            if (
                clip is not None
                and condition in conditions
                and record.get("pipeline_version") == INFERENCE_PIPELINE_VERSION
                and record.get("prompt") == prompts[condition]
                and record.get("source_frame_indices") == clip.get("frame_indices")
            ):
                result[(sequence_id, condition)] = record
    return result


def render_report(config: dict[str, Any], *, allow_partial: bool = False) -> Path:
    output_root = Path(config["output_root"])
    manifest = _load_json(output_root / "manifest.json")
    conditions = _manifest_conditions(manifest)
    expected = {
        (clip["sequence_id"], condition)
        for clip in manifest["clips"]
        for condition in conditions
    }
    prediction_map = _load_prediction_map(output_root, manifest=manifest)
    missing = sorted(expected.difference(prediction_map))
    if missing and not allow_partial:
        raise ValueError(f"NTU report is missing {len(missing)} predictions; first: {missing[0]}")

    report_root = output_root / "report"
    assets_root = report_root / "assets"
    if report_root.exists():
        shutil.rmtree(report_root)
    assets_root.mkdir(parents=True)
    fps = float(config.get("video", {}).get("fps", 3.0))
    cards = []
    report_clips = _select_report_clips(
        manifest["clips"],
        samples_per_class=int(config.get("report_samples_per_class", 2)),
    )
    for clip in report_clips:
        clip_assets = assets_root / clip["sequence_id"]
        clip_assets.mkdir(parents=True)
        videos = {}
        posters = {}
        for condition in conditions:
            frame_paths = [Path(frame["condition_paths"][condition]) for frame in clip["frames"]]
            video_path = clip_assets / f"{condition}.webm"
            _encode_webm(frame_paths, video_path, fps=fps)
            poster_path = clip_assets / f"{condition}.png"
            shutil.copy2(frame_paths[0], poster_path)
            videos[condition] = video_path.relative_to(report_root).as_posix()
            posters[condition] = poster_path.relative_to(report_root).as_posix()
        cards.append({"clip": clip, "videos": videos, "posters": posters})

    prompts = {
        condition: build_prompt(condition=condition, action_labels=manifest["action_labels"])
        for condition in conditions
    }
    html = _render_html(
        manifest=manifest,
        cards=cards,
        prediction_map=prediction_map,
        prompts=prompts,
    )
    report_path = report_root / "index.html"
    report_path.write_text(html, encoding="utf-8")
    write_benchmark_report(
        output_root=output_root,
        manifest=manifest,
        records=list(prediction_map.values()),
    )
    return report_path


def summarize_benchmark(
    records: Sequence[dict[str, Any]],
    *,
    action_labels: Sequence[str],
    conditions: Sequence[str] = CONDITIONS,
) -> dict[str, Any]:
    by_condition: dict[str, dict[str, Any]] = {}
    for condition in conditions:
        condition_records = [record for record in records if record["condition"] == condition]
        confusion = {
            truth: {prediction: 0 for prediction in action_labels}
            for truth in action_labels
        }
        per_action = {}
        for truth in action_labels:
            action_records = [record for record in condition_records if record["action"] == truth]
            correct = sum(bool(record.get("correct")) for record in action_records)
            per_action[truth] = {
                "correct": correct,
                "total": len(action_records),
                "accuracy": correct / len(action_records) if action_records else None,
            }
            for record in action_records:
                prediction = record.get("parsed_label")
                if prediction in confusion[truth]:
                    confusion[truth][prediction] += 1
        total = len(condition_records)
        correct = sum(bool(record.get("correct")) for record in condition_records)
        timings = [
            float(record["elapsed_seconds"])
            for record in condition_records
            if record.get("elapsed_seconds") is not None
        ]
        by_condition[condition] = {
            "correct": correct,
            "total": total,
            "accuracy": correct / total if total else None,
            "unparsed": sum(record.get("parsed_label") is None for record in condition_records),
            "mean_seconds": sum(timings) / len(timings) if timings else None,
            "per_action": per_action,
            "confusion": confusion,
        }
    return {
        "dataset": "NTU RGB+D 60",
        "split": "ntu60_48_cs",
        "conditions": by_condition,
    }


def write_benchmark_report(
    *,
    output_root: Path,
    manifest: dict[str, Any],
    records: Sequence[dict[str, Any]],
) -> Path:
    conditions = _manifest_conditions(manifest)
    benchmark = summarize_benchmark(
        records,
        action_labels=manifest["action_labels"],
        conditions=conditions,
    )
    benchmark["protocol"] = {
        "selected_clips_before_exclusions": int(
            manifest.get("selected_clips_before_exclusions", len(manifest.get("clips", [])))
        ),
        "evaluated_clips": len(manifest.get("clips", [])),
        "excluded_clips": len(manifest.get("excluded_clips", [])),
        "exclusion_policy": manifest.get("exclusion_policy"),
    }
    expected = len(manifest.get("clips", []))
    for metric in benchmark["conditions"].values():
        metric["expected"] = expected
        metric["complete"] = metric["total"] == expected and expected > 0
    benchmark["complete"] = all(metric["complete"] for metric in benchmark["conditions"].values())
    benchmark_root = output_root / "benchmark"
    benchmark_root.mkdir(parents=True, exist_ok=True)
    _write_json(benchmark_root / "summary.json", benchmark)
    with (benchmark_root / "per_action.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["action", *conditions])
        for action in manifest["action_labels"]:
            writer.writerow(
                [
                    action,
                    *[
                        _format_metric(benchmark["conditions"][condition]["per_action"][action])
                        for condition in conditions
                    ],
                ]
            )
    rows = "".join(
        "<tr>"
        f"<th>{escape(action)}</th>"
        + "".join(
            f"<td>{escape(_format_metric(benchmark['conditions'][condition]['per_action'][action]))}</td>"
            for condition in conditions
        )
        + "</tr>"
        for action in manifest["action_labels"]
    )
    totals = "".join(
        "<tr>"
        f"<th>{escape(CONDITION_LABELS[condition])}</th>"
        f"<td>{_format_metric(benchmark['conditions'][condition])}</td>"
        f"<td>{benchmark['conditions'][condition]['unparsed']}</td>"
        f"<td>{_format_seconds(benchmark['conditions'][condition]['mean_seconds'])}</td>"
        "</tr>"
        for condition in conditions
    )
    scope = _evaluation_scope(manifest)
    coverage = "; ".join(
        f"{CONDITION_LABELS[condition]}: {benchmark['conditions'][condition]['total']:,}/{expected:,}"
        for condition in conditions
    )
    if not benchmark["complete"]:
        scope = f"IN PROGRESS, partial results only. {scope}. Coverage: {coverage}"
    comparison_note = (
        "This uses every official-valid sample in the NTU60 48/12 cross-subject test set, matching the "
        "paper's action and subject protocol while following NTU's official missing-skeleton exclusion policy. "
        "Model results remain architecture-dependent: this benchmark uses qwen3.8:27b for all selected inputs, "
        "and DrAction + Qwen is not the jointly trained SkeletonLLM model."
        if int(manifest.get("samples_per_class", -1)) == 0
        else "Published full-test numbers are protocol references, not directly comparable with this subset."
    )
    favicon = '<link rel="icon" href="data:,">'
    if not benchmark["complete"]:
        favicon += '<meta http-equiv="refresh" content="60">'
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">{favicon}<title>NTU RGB+D benchmark</title><style>*{{box-sizing:border-box}}body{{font-family:system-ui,sans-serif;margin:24px;background:#f4f6f3;color:#17201d}}table{{border-collapse:collapse;width:100%;background:#fff;margin:18px 0}}th,td{{border:1px solid #c6cfca;padding:9px;text-align:left}}thead th{{background:#e5ebe7}}.note{{border-left:4px solid #b98213;padding:8px 12px;background:#fff;max-width:1000px}}@media(max-width:620px){{body{{margin:16px}}table{{display:block;max-width:100%;overflow-x:auto}}}}</style></head><body><h1>NTU RGB+D 60 benchmark</h1><p>Cross-subject {escape(manifest['split'])}; {escape(scope)}; qwen3.8:27b with condition-aware CoT and textual few-shot prompting.</p><p class="note">{escape(comparison_note)} Published references on NTU60 48/12: InternVL3-8B with fixed rendering 56.28%, SkeletonLLM 64.72%, GPT-4o + DrAction 43.52%, and GPT-5.4 + DrAction 53.18%.</p><h2>Overall</h2><table><thead><tr><th>Input</th><th>Accuracy</th><th>Unparsed</th><th>Mean latency</th></tr></thead><tbody>{totals}</tbody></table><h2>Per action</h2><table><thead><tr><th>Action</th>{''.join(f'<th>{escape(CONDITION_LABELS[condition])}</th>' for condition in conditions)}</tr></thead><tbody>{rows}</tbody></table></body></html>"""
    report_path = benchmark_root / "index.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


def _render_html(
    *,
    manifest: dict[str, Any],
    cards: list[dict[str, Any]],
    prediction_map: dict[tuple[str, str], dict[str, Any]],
    prompts: dict[str, str],
) -> str:
    conditions = _manifest_conditions(manifest)
    benchmark_clip_count = len(manifest.get("clips", cards))
    selected_records = [
        record for (_, condition), record in prediction_map.items() if condition in conditions
    ]
    summary = summarize_predictions(_as_closed_set(selected_records))
    metric_items = "".join(
        f'<div data-condition="{escape(condition)}">'
        f"<dt>{escape(CONDITION_LABELS[condition])}</dt>"
        f"<dd>{metric['correct']}/{metric['total']} ({metric['accuracy']:.1%})</dd>"
        "</div>"
        for condition in conditions
        if (metric := summary["by_condition"].get(condition)) is not None
    )
    overall_correct = sum(bool(record.get("correct")) for record in selected_records)
    overall_total = len(selected_records)
    overall_accuracy = f"{overall_correct / overall_total:.1%}" if overall_total else "pending"
    expected_predictions = benchmark_clip_count * len(conditions)
    completion_note = (
        f"IN PROGRESS: {overall_total:,}/{expected_predictions:,} predictions. "
        "Metrics below cover completed predictions only, not the full benchmark."
        if overall_total < expected_predictions
        else f"Complete: {overall_total:,}/{expected_predictions:,} predictions."
    )
    metric_items += (
        "<div><dt>Overall</dt>"
        f"<dd>{overall_correct}/{overall_total} ({overall_accuracy})</dd></div>"
    )
    fewshots = _extract_fewshot_examples(prompts[conditions[0]])
    fewshot_items = "".join(
        f"<li><code>{escape(item['label'])}</code><span>{escape(item['observation'])}</span></li>"
        for item in fewshots
    )
    prompt_panels = "".join(
        f'<details data-condition="{escape(condition)}">'
        f'<summary>{escape(CONDITION_LABELS[condition])} prompt</summary>'
        f"<pre>{escape(prompts[condition])}</pre></details>"
        for condition in conditions
    )
    condition_toggles = "".join(
        '<label class="condition-toggle">'
        f'<input type="checkbox" data-condition-toggle="{escape(condition)}" checked>'
        f"<span>{escape(CONDITION_LABELS[condition])}</span></label>"
        for condition in conditions
    )
    actions = sorted({card["clip"]["action"] for card in cards})
    action_options = "".join(
        f'<option value="{escape(action)}">{escape(action)}</option>' for action in actions
    )
    sections = []
    for card in cards:
        clip = card["clip"]
        sequence_id = clip["sequence_id"]
        media = "".join(
            f'<figure data-condition="{escape(condition)}">'
            f'<video controls loop muted playsinline preload="none" poster="{escape(card["posters"][condition])}" '
            f'data-sync-group="{escape(sequence_id)}"><source src="{escape(card["videos"][condition])}" '
            'type="video/webm"></video>'
            f"<figcaption>{escape(CONDITION_LABELS[condition])}</figcaption></figure>"
            for condition in conditions
        )
        rows = []
        for condition in conditions:
            record = prediction_map.get((sequence_id, condition))
            if record is None:
                rows.append(
                    f'<tr data-status="pending" data-condition="{escape(condition)}">'
                    f'<th>{escape(CONDITION_LABELS[condition])}</th>'
                    '<td data-label="Prediction">Pending</td>'
                    '<td data-label="Final evidence">Pending</td>'
                    '<td data-label="Latency">-</td></tr>'
                )
                continue
            parsed = record.get("parsed_label")
            status = "unparsed" if parsed is None else ("correct" if record.get("correct") else "incorrect")
            rows.append(
                f'<tr data-status="{status}" data-condition="{escape(condition)}">'
                f'<th>{escape(CONDITION_LABELS[condition])}</th>'
                f'<td data-label="Prediction"><span>{escape(status.title())}</span><code>{escape(str(parsed or "Not parsed"))}</code></td>'
                f'<td data-label="Final evidence">{escape(str(record.get("evidence") or "No final evidence returned."))}</td>'
                f'<td data-label="Latency">{float(record.get("elapsed_seconds", 0.0)):.2f}s</td></tr>'
            )
        sections.append(
            f'<section data-action="{escape(clip["action"])}"><header><div>'
            f'<h2>{escape(clip["action"])}</h2><p>{escape(sequence_id)} · subject {clip["subject"]} · '
            f'{escape(clip["viewpoint"])}</p></div><button type="button" data-play-group="{escape(sequence_id)}">'
            f'Play together</button></header><div class="media-grid">{media}</div>'
            '<table><thead><tr><th>Input</th><th>Prediction</th><th>Final evidence</th><th>Latency</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></section>'
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,">
<title>NTU RGB+D motion understanding demo</title><style>
*{{box-sizing:border-box}}[hidden]{{display:none!important}}body{{margin:0;background:#f3f5f2;color:#17201d;font-family:system-ui,sans-serif;line-height:1.45}}
main{{max-width:1680px;margin:auto;padding:28px}}h1{{font-size:2rem;margin:0 0 6px}}h2{{font-size:1.15rem;margin:0}}code{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace}}
.lede,.note,header p,figcaption{{color:#5c6862}}.lede{{margin:0}}.note{{border-left:4px solid #b98213;padding:8px 12px;margin:18px 0;background:#fff}}
.run-meta{{display:flex;flex-wrap:wrap;gap:8px 20px;margin:18px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;margin:20px 0 28px}}.metrics div{{border-left:4px solid #257d61;padding:5px 12px}}.metrics dt{{color:#596760;font-size:.82rem}}.metrics dd{{font-size:1.15rem;font-weight:700;margin:3px 0 0}}
.setup{{border-block:1px solid #c8d0cb;padding:8px 0 18px}}details{{border-top:1px solid #d9dfdb}}summary{{cursor:pointer;font-weight:650;padding:12px 2px}}.fewshots{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 24px;margin:0;padding:0 0 8px;list-style:none}}.fewshots li{{display:grid;grid-template-columns:180px 1fr;gap:10px;border-left:3px solid #d7a72d;padding:7px 10px}}.fewshots code{{font-weight:700;color:#755500}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;margin:0 0 14px;padding:14px;background:#e7ece8;border:1px solid #cbd4ce;font-size:.8rem;line-height:1.5}}
.toolbar{{display:flex;align-items:center;flex-wrap:wrap;gap:14px 24px;margin:22px 0 4px;padding:12px 0;border-bottom:1px solid #c8d0cb}}.action-filter,.condition-filter{{display:flex;align-items:center;flex-wrap:wrap;gap:8px 12px}}.filter-label{{font-weight:650}}.condition-toggle{{display:inline-flex;align-items:center;gap:6px;cursor:pointer}}.condition-toggle input{{width:17px;height:17px;margin:0;accent-color:#257d61}}.condition-toggle:has(input:disabled){{cursor:default;opacity:.65}}select,button{{font:inherit;color:#17201d;background:#fff;border:1px solid #9eaaa3;border-radius:6px;padding:8px 11px}}button{{cursor:pointer}}button:disabled{{cursor:wait;opacity:.7}}
section[data-action]{{padding:24px 0;border-bottom:1px solid #c8d0cb}}section>header{{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:14px}}header p,figcaption{{margin:4px 0 0}}.media-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:12px}}figure{{margin:0}}video{{display:block;width:100%;aspect-ratio:16/9;background:#090b0a;object-fit:contain;border:1px solid #aeb8b2}}
table{{width:100%;border-collapse:collapse;margin-top:18px;background:#fff}}th,td{{padding:10px;text-align:left;vertical-align:top;border:1px solid #cbd3ce}}th{{background:#e8ece9}}td code{{display:block;margin-top:4px;font-weight:700}}tr[data-status="correct"] td span{{color:#19704f}}tr[data-status="incorrect"] td span{{color:#b33c35}}tr[data-status="unparsed"] td span{{color:#8a6510}}
@media(max-width:1050px){{.metrics{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}@media(max-width:620px){{main{{padding:16px}}.media-grid,.fewshots{{grid-template-columns:1fr}}.fewshots li{{grid-template-columns:1fr;gap:3px}}section>header{{align-items:flex-start;flex-direction:column}}table,tbody,tr,th,td{{display:block;width:100%}}thead{{display:none}}tr{{border:1px solid #cbd3ce;margin-top:12px}}th,td{{border:0;border-bottom:1px solid #dce2de}}td:last-child{{border-bottom:0}}td[data-label]::before{{content:attr(data-label);display:block;color:#64716a;font-size:.76rem;font-weight:700;margin-bottom:3px}}}}
</style></head><body><main>
<h1>NTU RGB+D motion understanding demo</h1><p class="lede">Cross-subject {escape(manifest['split'])} {_evaluation_scope(manifest)} over the selected MHR and SkeletonLLM DrAction representations.</p>
<p class="note">{escape(completion_note)} <a href="../benchmark/index.html">Current benchmark totals</a></p>
<p class="note"><strong>Scope:</strong> DrAction uses the released pretrained renderer-only checkpoint. The authors have not released the final jointly trained InternVL3-8B SkeletonLLM checkpoint, so this condition is evaluated with the same Qwen model as the other inputs.</p>
<div class="run-meta"><span><strong>Model</strong> qwen3.8:27b</span><span><strong>Setup</strong> CoT + textual few-shot</span><span><strong>Frames</strong> 12 per clip</span><span><strong>Benchmark clips</strong> {benchmark_clip_count}</span><span><strong>Demo clips</strong> {len(cards)}</span></div>
<dl class="metrics">{metric_items}</dl>
<div class="setup"><details open><summary>Few-shot examples ({len(fewshots)})</summary><ol class="fewshots">{fewshot_items}</ol></details><details open><summary>Exact prompts by input condition</summary>{prompt_panels}</details></div>
<div class="toolbar"><div class="action-filter"><label class="filter-label" for="action-filter">Action</label><select id="action-filter"><option value="all">All actions</option>{action_options}</select></div><div class="condition-filter" role="group" aria-labelledby="condition-filter-label"><span class="filter-label" id="condition-filter-label">Inputs</span>{condition_toggles}</div></div>
{"".join(sections)}
</main><script>
const filter=document.getElementById('action-filter');filter.addEventListener('change',()=>{{document.querySelectorAll('section[data-action]').forEach(section=>{{section.hidden=filter.value!=='all'&&section.dataset.action!==filter.value;}});}});
const conditionToggles=[...document.querySelectorAll('[data-condition-toggle]')];
function applyConditionFilter(){{const enabled=new Set(conditionToggles.filter(input=>input.checked).map(input=>input.dataset.conditionToggle));document.querySelectorAll('[data-condition]').forEach(element=>{{element.hidden=!enabled.has(element.dataset.condition);if(element.hidden)element.querySelectorAll('video').forEach(video=>video.pause());}});conditionToggles.forEach(input=>{{input.disabled=input.checked&&enabled.size===1;}});document.querySelectorAll('button[data-play-group]').forEach(button=>{{button.textContent='Play together';}});}}
conditionToggles.forEach(input=>input.addEventListener('change',applyConditionFilter));applyConditionFilter();
function waitUntilPlayable(video){{if(video.readyState>=2)return Promise.resolve();return new Promise((resolve,reject)=>{{const cleanup=()=>{{video.removeEventListener('loadeddata',ready);video.removeEventListener('error',failed);}};const ready=()=>{{cleanup();resolve();}};const failed=()=>{{cleanup();reject(video.error||new Error('Video failed to load'));}};video.addEventListener('loadeddata',ready);video.addEventListener('error',failed);video.preload='auto';video.load();}});}}
document.querySelectorAll('button[data-play-group]').forEach(button=>{{button.addEventListener('click',async()=>{{const videos=[...document.querySelectorAll(`video[data-sync-group="${{button.dataset.playGroup}}"]`)].filter(video=>!video.closest('[data-condition]').hidden);if(videos.every(video=>!video.paused)){{videos.forEach(video=>video.pause());button.textContent='Play together';return;}}button.disabled=true;button.textContent='Loading...';try{{await Promise.all(videos.map(waitUntilPlayable));const start=videos[0].currentTime;videos.forEach(video=>video.currentTime=start);await Promise.all(videos.map(video=>video.play()));button.textContent='Pause together';}}catch(error){{videos.forEach(video=>video.pause());console.error(error);button.textContent='Playback failed';setTimeout(()=>button.textContent='Play together',1500);}}finally{{button.disabled=false;}}}});}});
</script></body></html>"""


def _read_video_frame(capture: cv2.VideoCapture, frame_index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame_bgr = capture.read()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"Unable to read NTU RGB frame {frame_index}")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _clip_cache_matches(
    payload: dict[str, Any], *, conditions: Sequence[str] = CONDITIONS
) -> bool:
    frames = payload.get("frames", [])
    return (
        payload.get("pipeline_version") == PREPARE_PIPELINE_VERSION
        and bool(frames)
        and all(
            bool(frame.get("condition_paths", {}).get(condition))
            and Path(frame["condition_paths"][condition]).is_file()
            for frame in frames
            for condition in conditions
        )
    )


def _select_report_clips(
    clips: Sequence[dict[str, Any]], *, samples_per_class: int
) -> list[dict[str, Any]]:
    if samples_per_class < 1:
        return list(clips)
    counts: dict[str, int] = {}
    selected = []
    for clip in clips:
        action = str(clip["action"])
        count = counts.get(action, 0)
        if count >= samples_per_class:
            continue
        selected.append(clip)
        counts[action] = count + 1
    return selected


def _manifest_conditions(manifest: dict[str, Any]) -> tuple[str, ...]:
    conditions = tuple(str(value) for value in manifest.get("conditions", CONDITIONS))
    unknown = sorted(set(conditions).difference(CONDITIONS))
    if unknown or not conditions or len(conditions) != len(set(conditions)):
        raise ValueError(f"Invalid NTU manifest conditions: {conditions}")
    return conditions


def _format_metric(metric: dict[str, Any]) -> str:
    accuracy = metric.get("accuracy")
    if accuracy is None:
        return "-"
    return f"{metric['correct']}/{metric['total']} ({float(accuracy):.1%})"


def _format_seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}s"


def _evaluation_scope(manifest: dict[str, Any]) -> str:
    clip_count = len(manifest.get("clips", []))
    clip_word = "clip" if clip_count == 1 else "clips"
    if int(manifest.get("samples_per_class", -1)) == 0:
        excluded = len(manifest.get("excluded_clips", []))
        if excluded:
            selected = int(manifest.get("selected_clips_before_exclusions", clip_count + excluded))
            return (
                f"complete protocol test set ({clip_count:,} {clip_word}; {excluded:,} official "
                f"missing/incomplete skeleton clips excluded from {selected:,} selected)"
            )
        return f"complete protocol test set ({clip_count:,} {clip_word})"
    return f"balanced subset ({clip_count:,} {clip_word})"


def _exclude_official_missing_skeletons(
    sequences: Sequence[NTUSequence],
) -> tuple[list[NTUSequence], list[dict[str, Any]]]:
    missing_ids = load_official_missing_skeleton_ids()
    valid = []
    excluded = []
    for sequence in sequences:
        if sequence.sequence_id not in missing_ids:
            valid.append(sequence)
            continue
        excluded.append(
            {
                "sequence_id": sequence.sequence_id,
                "action_id": sequence.ids.action,
                "action": sequence.action,
                "reason": "official_missing_or_incomplete_skeleton",
                "skeleton_path": str(sequence.skeleton_path),
                "rgb_path": str(sequence.rgb_path),
            }
        )
    return valid, excluded


def _prepare_manifest_path(
    output_root: Path, *, shard_count: int, shard_index: int
) -> Path:
    if shard_count == 1:
        return output_root / "manifest.json"
    return output_root / f"manifest.prepare-shard-{shard_index:03d}-of-{shard_count:03d}.json"


def _select_shard_items(
    items: Sequence[Any], *, shard_count: int, shard_index: int
) -> list[Any]:
    return [
        item
        for item_index, item in enumerate(items)
        if item_index % shard_count == shard_index
    ]


def _select_prepare_shard(
    sequences: Sequence[NTUSequence],
    *,
    artifacts_root: Path,
    conditions: Sequence[str],
    overwrite: bool,
    shard_count: int,
    shard_index: int,
) -> list[NTUSequence]:
    if overwrite or shard_count == 1:
        return _select_shard_items(
            sequences, shard_count=shard_count, shard_index=shard_index
        )
    pending = []
    cached = []
    for sequence in sequences:
        cache_path = (
            artifacts_root
            / f"A{sequence.ids.action:03d}"
            / sequence.sequence_id
            / "clip.json"
        )
        target = cached
        if not cache_path.is_file() or not _clip_cache_matches(
            _load_json(cache_path), conditions=conditions
        ):
            target = pending
        target.append(sequence)
    return [
        *_select_shard_items(
            pending, shard_count=shard_count, shard_index=shard_index
        ),
        *_select_shard_items(
            cached, shard_count=shard_count, shard_index=shard_index
        ),
    ]


def _predictions_path(
    output_root: Path, *, shard_count: int, shard_index: int
) -> Path:
    if shard_count == 1:
        return output_root / "predictions.jsonl"
    return output_root / f"predictions.shard-{shard_index:03d}-of-{shard_count:03d}.jsonl"


def _prediction_files(output_root: Path) -> list[Path]:
    paths = []
    legacy = output_root / "predictions.jsonl"
    if legacy.is_file():
        paths.append(legacy)
    paths.extend(sorted(output_root.glob("predictions.shard-*-of-*.jsonl")))
    if not paths:
        raise FileNotFoundError(f"No NTU prediction files found under {output_root}")
    return paths


def _select_shard_jobs(
    jobs: Sequence[tuple[dict[str, Any], str]],
    *,
    completed: set[tuple[str, str]],
    shard_count: int,
    shard_index: int,
) -> list[tuple[dict[str, Any], str]]:
    return [
        job
        for job_index, job in enumerate(jobs)
        if job_index % shard_count == shard_index
        and (job[0]["sequence_id"], job[1]) not in completed
    ]


def _as_closed_set(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**record, "prompt_mode": "closed_set"} for record in records]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = resolve_config(load_config(args.config), args)
    if args.stage == "all" and args.shard_count > 1:
        raise ValueError(
            "Sharded runs must execute prepare, merge-prepare, infer, and report as separate stages"
        )
    if args.stage in {"prepare", "all"}:
        prepare_demo(config, args)
    if args.stage == "merge-prepare":
        merged = merge_prepare_manifests(config)
        print(
            json.dumps(
                {
                    "manifest": str(Path(config["output_root"]) / "manifest.json"),
                    "clips": len(merged["clips"]),
                    "excluded_clips": len(merged.get("excluded_clips", [])),
                }
            )
        )
    if args.stage in {"infer", "all"}:
        run_inference(config, args)
    if args.stage in {"report", "all"}:
        print(json.dumps({"report": str(render_report(config, allow_partial=args.allow_partial))}))
    if args.stage == "benchmark":
        output_root = Path(config["output_root"])
        manifest = _load_json(output_root / "manifest.json")
        records = list(_load_prediction_map(output_root, manifest=manifest).values())
        print(json.dumps({"benchmark": str(write_benchmark_report(
            output_root=output_root, manifest=manifest, records=records,
        ))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
