"""Build auditable person-free NTU backgrounds without changing cached MHR fits."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import subprocess
import warnings

import cv2
import numpy as np
import torch

from run_ntu_extensions import (
    BACKGROUND_CONTEXT,
    ROOT,
    file_hash,
    fingerprint,
    load_suite,
)
from run_ntu_rgbd_demo import _load_json, _read_video_frame, _write_json
from run_penn_action_mesh_demo import _mesh_render_config, _save_rgb, _world_vertices
from preprocessing.datasets.ntu_rgbd import load_ntu_skeleton
from preprocessing.detectors.sam3d_body import SAM3DBodyWrapper
from preprocessing.rendering import (
    MeshRgbRenderer,
    composite_mesh_rgba,
    extract_mhr_faces,
)
from preprocessing.rendering.mhr_topology import load_mhr_model


def masked_temporal_background(frames: np.ndarray, masks: np.ndarray, minimum: int = 2):
    if frames.ndim != 4 or frames.shape[-1] != 3 or masks.shape != frames.shape[:3]:
        raise ValueError("Expected TxHxWx3 frames and TxHxW masks")
    if not len(frames) or minimum < 1:
        raise ValueError("Frames and minimum observations must be positive")
    counts = (~masks.astype(bool)).sum(axis=0)
    missing = counts < minimum
    background = np.empty(frames.shape[1:], dtype=np.uint8)
    for start in range(0, frames.shape[1], 32):
        values = frames[:, start : start + 32].astype(np.float32)
        values[masks[:, start : start + 32].astype(bool)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(values, axis=0)
        background[start : start + 32] = np.nan_to_num(median, nan=0).astype(np.uint8)
    return background, missing, counts


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels < 0:
        raise ValueError("Mask dilation must be nonnegative")
    mask = mask.astype(np.uint8)
    if pixels:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1)
        )
        mask = cv2.dilate(mask, kernel)
    return mask.astype(bool)


def background_root(config: dict) -> Path:
    path = Path(config["output_root"]) / "background"
    path.mkdir(parents=True, exist_ok=True)
    return path


def clip_root(config: dict, clip: dict) -> Path:
    return background_root(config) / "artifacts" / clip["sequence_id"]


def check_contract(config: dict) -> str:
    root = background_root(config)
    contract = {
        "version": "ntu_background_v1",
        "settings": config["background"],
        "source_manifest_sha256": file_hash(
            Path(config["source_root"]) / "manifest.json"
        ),
    }
    path = root / "contract.json"
    if path.exists() and _load_json(path) != contract:
        raise ValueError("Background contract changed; use a new output root")
    _write_json(path, contract)
    return fingerprint(contract)


def masks_and_candidates(config: dict, clips: list[dict]) -> None:
    cfg = config["background"]
    detector = SAM3DBodyWrapper(
        cfg["checkpoint_root"],
        repo_root=ROOT,
        device="cuda:0",
        use_mask=True,
        segmentor_name="sam3",
        segmentor_path=cfg["segmentor_path"],
        segmentor_score_threshold=cfg["segmentor_score_threshold"],
    )
    try:
        for clip in clips:
            target = clip_root(config, clip)
            info = target / "background.json"
            if info.exists():
                continue
            target.mkdir(parents=True, exist_ok=True)
            skeleton = load_ntu_skeleton(Path(clip["skeleton_path"]))
            last_index = min(clip["video_frames"], skeleton.num_frames) - 1
            indices = sorted(
                set(
                    np.linspace(
                        0, last_index, cfg["candidate_frames"], dtype=int
                    ).tolist()
                    + clip["frame_indices"]
                )
            )
            small_frames, small_masks, audit = [], [], []
            width, height = clip["image_size"]
            small_width = min(width, cfg["background_width"])
            small_size = (small_width, round(height * small_width / width))
            capture = cv2.VideoCapture(clip["rgb_path"])
            empty_index = None
            try:
                for index in indices:
                    frame_dir = target / "observations" / f"{index:05d}"
                    frame_dir.mkdir(parents=True, exist_ok=True)
                    rgb = _read_video_frame(capture, index)
                    mask_path = frame_dir / "person_mask.png"
                    if mask_path.exists():
                        raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
                    else:
                        raw = detector.predict_person_masks(rgb)["union_mask"] > 0
                        boxes = skeleton.bboxes_xyxy(
                            index, image_size=(width, height), padding_fraction=0.08
                        )
                        for x1, y1, x2, y2 in boxes.astype(int):
                            region = raw[
                                max(y1, 0) : min(y2 + 1, height),
                                max(x1, 0) : min(x2 + 1, width),
                            ]
                            if not region.size or region.mean() < 0.02:
                                raise RuntimeError(
                                    f"SAM3 missed a tracked person: {clip['sequence_id']} frame {index}"
                                )
                        if not cv2.imwrite(str(mask_path), raw.astype(np.uint8) * 255):
                            raise OSError(f"Failed to write {mask_path}")
                    mask = dilate_mask(raw, cfg["dilate_pixels"])
                    resized_rgb = cv2.resize(
                        rgb, small_size, interpolation=cv2.INTER_AREA
                    )
                    # Area resizing + any coverage preserves thin foreground pixels.
                    resized_mask = (
                        cv2.resize(
                            mask.astype(np.float32),
                            small_size,
                            interpolation=cv2.INTER_AREA,
                        )
                        > 0
                    )
                    small_frames.append(resized_rgb)
                    small_masks.append(resized_mask)
                    audit.append(
                        {
                            "source_frame_index": index,
                            "person_fraction": float(raw.mean()),
                            "mask_path": str(mask_path),
                        }
                    )
                    if not raw.any() and empty_index is None:
                        empty_index = len(small_frames) - 1
            finally:
                capture.release()
            frames, masks = np.stack(small_frames), np.stack(small_masks)
            if empty_index is not None:
                background = frames[empty_index]
                missing = np.zeros(background.shape[:2], dtype=bool)
                method = "observed_empty_frame"
            else:
                background, missing, counts = masked_temporal_background(
                    frames, masks, cfg["minimum_visible_observations"]
                )
                np.savez_compressed(target / "observation_counts.npz", count=counts)
                method = "masked_temporal_median"
            _save_rgb(target / "observed_background.png", background)
            # Unobserved pixels use the least-occluded observed frame as the eraser input.
            # They remain marked for erasure and are never silently used as clean background.
            anchor = frames[int(np.argmin(masks.mean(axis=(1, 2))))]
            input_image = background.copy()
            input_image[missing] = anchor[missing]
            _save_rgb(target / "inpaint_input.png", input_image)
            cv2.imwrite(
                str(target / "inpaint_mask.png"), missing.astype(np.uint8) * 255
            )
            if not missing.any():
                _save_rgb(target / "static_background.png", background)
            _write_json(
                info,
                {
                    "method": method,
                    "inpaint_required": bool(missing.any()),
                    "unobserved_fraction": float(missing.mean()),
                    "frames": audit,
                    "empty_source_frame": None
                    if empty_index is None
                    else indices[empty_index],
                    "static_resolution": list(small_size),
                    "settings": cfg,
                },
            )
            print(
                f"Background masks {clip['sequence_id']}: missing={missing.mean():.4f}",
                flush=True,
            )
    finally:
        del detector
        gc.collect()
        torch.cuda.empty_cache()


def inpaint(config: dict, clips: list[dict]) -> None:
    cfg = config["background"]
    jobs = []
    for clip in clips:
        target = clip_root(config, clip)
        if not (target / "background.json").exists():
            raise FileNotFoundError(f"Background masks not prepared: {target}")
        if (target / "static_background.png").exists():
            continue
        jobs.append({"root": str(target)})
    if not jobs:
        return
    plan = background_root(config) / "inpaint_jobs.json"
    _write_json(plan, {"jobs": jobs, "settings": cfg})
    subprocess.run(
        [
            cfg["omnieraser_python"],
            str(ROOT / "scripts/ntu_omnieraser_worker.py"),
            str(plan),
        ],
        check=True,
    )


def compose(config: dict, clips: list[dict]) -> None:
    cfg = config["background"]
    topology_model = load_mhr_model(
        cfg["checkpoint_root"], repo_root=ROOT, device="cpu"
    )
    faces = extract_mhr_faces(topology_model)
    del topology_model
    gc.collect()
    for clip in clips:
        target = clip_root(config, clip)
        if (target / "clip.json").exists():
            continue
        clean = cv2.imread(str(target / "static_background.png"))
        if clean is None:
            raise FileNotFoundError(f"No finished static background: {target}")
        width, height = clip["image_size"]
        clean = cv2.resize(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB), (width, height))
        capture = cv2.VideoCapture(clip["rgb_path"])
        renderer = None
        frames = []
        try:
            for index, frame in enumerate(clip["frames"]):
                rgb = _read_video_frame(capture, frame["source_frame_index"])
                mask_path = (
                    target
                    / "observations"
                    / f"{frame['source_frame_index']:05d}"
                    / "person_mask.png"
                )
                raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if raw is None:
                    raise FileNotFoundError(mask_path)
                mask = dilate_mask(raw > 0, cfg["dilate_pixels"])
                dynamic = rgb.copy()
                dynamic[mask] = 0
                rgba = np.zeros((height, width, 4), dtype=np.uint8)
                if frame["intrinsic"] is not None:
                    intrinsic = np.asarray(frame["intrinsic"], dtype=np.float32)
                    if renderer is None:
                        renderer = MeshRgbRenderer(
                            faces,
                            (width, height),
                            intrinsic,
                            _mesh_render_config(cfg["mesh"]),
                        )
                    with np.load(frame["pose_path"], allow_pickle=False) as pose:
                        rgba = renderer.render_rgba(
                            _world_vertices(dict(pose)), intrinsic=intrinsic
                        )
                arrays = {
                    "static_background": clean,
                    "dynamic_background": dynamic,
                    "mesh_static_background": composite_mesh_rgba(rgba, clean),
                    "mesh_dynamic_background": composite_mesh_rgba(rgba, dynamic),
                }
                paths = {}
                for condition, array in arrays.items():
                    path = target / "frames" / f"{index:03d}" / f"{condition}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    _save_rgb(path, array)
                    paths[condition] = str(path)
                frames.append({**frame, "condition_paths": paths})
        finally:
            capture.release()
            if renderer is not None:
                renderer.close()
        result = {
            **clip,
            "frames": frames,
            "conditions": list(BACKGROUND_CONTEXT),
            "background_provenance": _load_json(target / "background.json"),
        }
        _write_json(target / "clip.json", result)
        print(f"Composed {clip['sequence_id']}", flush=True)


def write_manifest(config: dict, original: dict, *, allow_partial=False):
    clips = []
    for clip in original["clips"]:
        path = clip_root(config, clip) / "clip.json"
        if path.exists():
            clips.append(_load_json(path))
    if len(clips) != len(original["clips"]) and not allow_partial:
        raise ValueError(
            f"Only {len(clips)}/{len(original['clips'])} backgrounds prepared"
        )
    manifest = {
        **original,
        "clips": clips,
        "conditions": list(BACKGROUND_CONTEXT),
        "expected_clips": len(original["clips"]),
        "complete": len(clips) == len(original["clips"]),
    }
    _write_json(background_root(config) / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/eval/ntu_rgbd_extensions.yaml"
    )
    parser.add_argument(
        "--stage",
        choices=["masks", "inpaint", "compose", "manifest", "all"],
        default="all",
    )
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    config = load_suite(args.config)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["physical_gpu"])
    os.environ["EGL_DEVICE_ID"] = str(config["physical_gpu"])
    check_contract(config)
    original = _load_json(Path(config["source_root"]) / "manifest.json")
    clips = original["clips"][: args.max_clips] if args.max_clips else original["clips"]
    for stage, function in [
        ("masks", masks_and_candidates),
        ("inpaint", inpaint),
        ("compose", compose),
    ]:
        if args.stage in (stage, "all"):
            function(config, clips)
    if args.stage in ("manifest", "compose", "all"):
        write_manifest(config, original, allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
