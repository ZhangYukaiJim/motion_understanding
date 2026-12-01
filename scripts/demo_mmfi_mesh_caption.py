"""Reconstruct an MM-Fi SMPL export, render predicted meshes, and caption them."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from motion_understanding.data.mmfi_smpl import (
    display_camera,
    export_summary,
    load_export,
    load_neutral_smpl,
    reconstruct,
)


DETAILED_PROMPT = (
    "These images are evenly sampled frames from one continuous human motion "
    "sequence, shown in chronological order. Describe the person's visible "
    "movement in one or two concise sentences. Focus on what the arms, legs, "
    "and torso do over time. Describe only motion supported by the images; "
    "do not invent objects, interactions, or a scene. If the action is unclear, "
    "describe the observable movement rather than guessing a specific activity."
)

PROMPT = (
    "These chronological frames show a single motion. Summarize the overall "
    "activity in one short sentence of 3 to 10 words, like a video title. State "
    "what the person is doing at the activity level rather than narrating "
    "individual movements. Do not mention body parts, pose details, appearance, "
    "or background. Use only visible evidence; do not invent objects or context. "
    "If no specific activity is clear, use a general motion description. "
    "Output only the caption."
)
PROMPTS = {"general": PROMPT, "detailed": DETAILED_PROMPT}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def select_sequences(sequences, count, indices=None, numbers=None):
    if numbers is not None:
        if indices is not None or len(set(numbers)) != len(numbers):
            raise ValueError("Use unique sequence numbers or list indices")
        selected = []
        for number in numbers:
            matches = [
                i
                for i, sequence in enumerate(sequences)
                if sequence.get("seq_number_1based") == number
            ]
            if len(matches) != 1:
                raise ValueError(f"Sequence number {number} has {len(matches)} matches")
            selected.append(matches[0])
        return selected
    if indices is not None:
        if len(set(indices)) != len(indices) or any(
            i < 0 or i >= len(sequences) for i in indices
        ):
            raise ValueError("Sequence indices must be unique and in range")
        return indices
    # Prespecified selection uses input order, not fit quality or model outputs.
    seen, selected = set(), []
    for index, sequence in enumerate(sequences):
        if sequence["action"] not in seen:
            seen.add(sequence["action"])
            selected.append(index)
            if len(selected) == count:
                break
    return selected


def write_html(root, records, captioned):
    cards = []
    for record in records:
        name = record["directory"]
        window = record.get("window_seconds")
        window_text = (
            f"<p>First {window[1]:g} seconds · sampled at {record['sampling_fps']:g} FPS for captioning.</p>"
            if window
            else ""
        )
        caption = html.escape(
            record.get("caption", "Caption not generated (render-only mode).")
        )
        cards.append(
            f"<article><h2>Sequence {record.get('sequence_number_1based', record['sequence_index'])} · "
            f"{html.escape(record['scene'])} / {html.escape(record['subject'])} / "
            f"{html.escape(record['action'])}</h2>"
            + window_text
            + f'<video controls loop muted playsinline preload="metadata" '
            f'poster="{name}/frames/000000.png" src="{name}/mesh.mp4"></video>'
            f'<p class="caption">{caption}</p>'
            f"<details><summary>Sampled model inputs and provenance</summary>"
            f'<img src="{name}/contact_sheet.jpg" alt="Chronological sampled input frames">'
            f"<p>Predicted SMPL parameters; {record['num_frames']} frames. "
            f"Playback: {record['playback_fps_assumption']:g} FPS; "
            f"view yaw: {record['camera'].get('view_yaw_degrees', 0):g}°. "
            f"Action ID is report metadata and was not supplied to the VLM.</p>"
            f'<a href="{name}/record.json">Record</a></details></article>'
        )
    root.joinpath("index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>MM-Fi mesh motion captions</title><style>"
        "body{font:17px/1.55 system-ui;background:#10151d;color:#edf2f8;max-width:1100px;"
        "margin:auto;padding:28px}h1{font-size:32px}article{background:#1b2431;padding:24px;"
        "border-radius:14px;margin:24px 0}video{width:min(100%,512px);display:block;"
        "margin:auto}img{width:100%}.caption{font-size:20px}a{color:#8fcaff}"
        "</style><h1>MM-Fi · predicted mesh motion captioning</h1>"
        f"<p>{'Qwen3.5-9B captions from 12 chronological images per sequence.' if captioned else 'Render-only preview.'} "
        "Meshes are reconstructed from predicted SMPL fits, not ground-truth poses. "
        "A fixed virtual camera preserves movement across frames. "
        "Playback speed is illustrative: the source frame rate was not exported. "
        "This is a feasibility demo, not a caption-accuracy evaluation.</p>"
        + "".join(cards)
        + "</html>"
    )


def render_sequence(root, sequence, index, body_model, args):
    # Keep the existing renderer independent from the main package installation.
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "data_preprocessing/src")
    )
    from preprocessing.rendering.mesh_rgb_renderer import (
        MeshRgbRenderer,
        composite_mesh_rgba,
    )

    directory = f"sequence_{index:03d}"
    output = root / directory
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True)
    indices = np.arange(len(sequence["pred_pose"]))
    vertices, joints = reconstruct(body_model, sequence, indices)
    camera_vertices, intrinsic, camera = display_camera(
        vertices, args.size, yaw_degrees=args.view_yaw_degrees
    )
    # Export actual predicted geometry for reuse; the licensed body model is not copied.
    np.savez_compressed(
        output / "predicted_geometry.npz",
        vertices=vertices,
        joints=joints,
        faces=body_model.faces,
        frame_indices=indices,
    )
    samples = np.rint(np.linspace(0, len(indices) - 1, min(12, len(indices)))).astype(
        int
    )
    background = np.full((args.size, args.size, 3), 20, dtype=np.uint8)
    # The active Conda shell's ffmpeg lacks libx264; use an encoder that actually
    # supports browser-playable H.264 instead of assuming the first PATH entry.
    ffmpeg = None
    for candidate in dict.fromkeys(["/usr/bin/ffmpeg", shutil.which("ffmpeg")]):
        if candidate and Path(candidate).is_file():
            encoders = subprocess.check_output(
                [candidate, "-hide_banner", "-encoders"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            if " libx264 " in encoders:
                ffmpeg = candidate
                break
    if ffmpeg is None:
        raise RuntimeError("An ffmpeg build with libx264 is required")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{args.size}x{args.size}",
        "-r",
        str(args.playback_fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output / "mesh.mp4"),
    ]
    with (output / "ffmpeg.log").open("w") as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            with MeshRgbRenderer(
                body_model.faces, (args.size, args.size), intrinsic
            ) as renderer:
                for frame_index, frame_vertices in enumerate(camera_vertices):
                    rgba = renderer.render_rgba([frame_vertices])
                    if not np.any(rgba[..., 3]):
                        raise ValueError(f"Empty rendered frame: {frame_index}")
                    rgb = composite_mesh_rgba(rgba, background)
                    Image.fromarray(rgb).save(frames_dir / f"{frame_index:06d}.png")
                    process.stdin.write(rgb.tobytes())
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"ffmpeg failed; see {output / 'ffmpeg.log'}")
        except BaseException:
            process.kill()
            process.wait()
            raise
    sheet = Image.new("RGB", (4 * 240, 3 * 264), "#141414")
    draw = ImageDraw.Draw(sheet)
    for slot, frame_index in enumerate(samples):
        with Image.open(frames_dir / f"{frame_index:06d}.png") as image:
            sheet.paste(image.resize((240, 240)), ((slot % 4) * 240, (slot // 4) * 264))
        draw.text(
            ((slot % 4) * 240 + 8, (slot // 4) * 264 + 242),
            f"Frame {frame_index}",
            fill="white",
        )
    sheet.save(output / "contact_sheet.jpg", quality=95)
    record = {
        "sequence_index": index,
        "sequence_number_1based": sequence["seq_number_1based"],
        "seq_idx": sequence["seq_idx"],
        "scene": sequence["scene"],
        "subject": sequence["subject"],
        "action": sequence["action"],
        "directory": directory,
        "num_frames": len(indices),
        "vertex_count": vertices.shape[1],
        "triangle_count": len(body_model.faces),
        "geometry_source": "pred_* only",
        "original_translation_preserved": True,
        "temporal_smoothing": False,
        "camera": camera,
        "playback_fps_assumption": args.playback_fps,
        "sample_indices": samples.tolist(),
        "sample_sha256": [digest(frames_dir / f"{i:06d}.png") for i in samples],
        "geometry_sha256": digest(output / "predicted_geometry.npz"),
        "video_sha256": digest(output / "mesh.mp4"),
        "ffmpeg": ffmpeg,
        "predicted_root_joint_max_error": float(
            np.max(np.abs(joints[:, 0] - sequence["predicted_keypoints"][:, 0]))
        ),
    }
    save_json(output / "record.json", record)
    print(f"Rendered {directory}: {len(indices)} frames", flush=True)
    return record


def caption(root, records, args, report_writer=write_html):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    # Reuse the checked, CPU-staged BF16 loader; no pruning/ToMe hooks are applied.
    from run_ntu_mesh_tome import idle, load_checkpoint
    from evaluate_ntu_mesh_token_conditions import process_images

    style = getattr(args, "prompt_style", "general")
    prompt = PROMPTS[style]
    if not idle([args.gpu]):
        raise RuntimeError(f"GPU {args.gpu} is occupied; rendered artifacts are saved")
    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    model, receipt = load_checkpoint(
        Qwen3_5ForConditionalGeneration, args.model, {"": args.gpu}
    )
    save_json(root / "loading_receipt.json", receipt)
    save_json(
        root / "caption_contract.json",
        {
            "model": str(args.model),
            "model_config_sha256": digest(args.model / "config.json"),
            "checkpoint_download_manifest_sha256": digest(
                args.model / "download_manifest.json"
            ),
            "prompt": prompt,
            "prompt_style": style,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "do_sample": False,
            "enable_thinking": False,
            "max_new_tokens": 160,
            "input": "12 separate chronological images, not native video tokens",
            "min_pixels": 4096,
            "max_pixels": 200704,
            "dtype": "bfloat16",
            "attention": "sdpa",
            "gpu": args.gpu,
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "hardware": subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
            ),
        },
    )
    with torch.inference_mode():
        for record in records:
            images = []
            for i in record["sample_indices"]:
                with Image.open(
                    root / record["directory"] / "frames" / f"{i:06d}.png"
                ) as image:
                    images.append(image.convert("RGB"))
            inputs = process_images(processor, model, images, prompt)
            started = time.monotonic()
            output = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=160,
                use_cache=True,
                logits_to_keep=1,
            )
            generated = output[0, inputs["input_ids"].shape[1] :].tolist()
            record.update(
                caption=processor.tokenizer.decode(
                    generated, skip_special_tokens=True
                ).strip(),
                generated_ids=generated,
                input_token_count=inputs["input_ids"].shape[1],
                image_grid_thw=inputs["image_grid_thw"].tolist(),
                elapsed_seconds=time.monotonic() - started,
            )
            save_json(root / record["directory"] / "record.json", record)
            (root / record["directory"] / "caption.txt").write_text(
                record["caption"] + "\n"
            )
            print(f"{record['directory']}: {record['caption']}", flush=True)
            report_writer(root, records, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pickle", type=Path, required=True)
    parser.add_argument(
        "--smpl-model",
        type=Path,
        default=Path("/opt/data/weights/smpl/SMPL_NEUTRAL.pkl"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", type=int, default=3)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--sequence-indices",
        type=int,
        nargs="+",
        help="Zero-based positions in the exported list",
    )
    selection.add_argument(
        "--sequence-numbers",
        type=int,
        nargs="+",
        help="Original seq_number_1based IDs, not list positions",
    )
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--playback-fps", type=float, default=30)
    parser.add_argument(
        "--view-yaw-degrees",
        type=float,
        default=0,
        help="Fixed view rotation around source +Y; 180 shows the opposite side",
    )
    parser.add_argument(
        "--model", type=Path, default=Path("/data/shared/models/Qwen3.5-9B")
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--prompt-style", choices=sorted(PROMPTS), default="general")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument(
        "--caption-existing",
        action="store_true",
        help="Caption saved renders without re-rendering",
    )
    args = parser.parse_args()
    if (
        args.size < 32
        or args.size % 2
        or args.playback_fps <= 0
        or args.sequences < 1
        or not np.isfinite([args.playback_fps, args.view_yaw_degrees]).all()
    ):
        parser.error(
            "Need finite positive FPS/count, finite yaw, and even image size >= 32"
        )
    # Apply to this process only. The system has both Mesa and NVIDIA EGL vendors.
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    vendor = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if vendor.exists():
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(vendor))
    import torch

    torch.set_num_threads(4)
    data = load_export(args.pickle)
    if data["meta"].get("smpl_gender") != "neutral":
        raise ValueError("This demo requires an explicitly neutral SMPL export")
    if args.caption_existing:
        contract = json.loads((args.output / "render_contract.json").read_text())
        if contract["input_sha256"] != digest(args.pickle):
            raise ValueError("Input changed since rendering")
        records = [
            json.loads(p.read_text())
            for p in sorted(args.output.glob("sequence_*/record.json"))
        ]
        if not records:
            raise ValueError("No saved renders")
        for record in records:
            hashes = [
                digest(args.output / record["directory"] / "frames" / f"{i:06d}.png")
                for i in record["sample_indices"]
            ]
            if hashes != record["sample_sha256"]:
                raise ValueError("Saved VLM input frames changed")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        sources = args.output / "source_snapshot"
        sources.mkdir()
        for source in [
            Path(__file__),
            Path(__file__).resolve().parents[1]
            / "src/motion_understanding/data/mmfi_smpl.py",
        ]:
            shutil.copy2(source, sources / source.name)
        save_json(args.output / "inspection.json", export_summary(data))
        save_json(
            args.output / "render_contract.json",
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "input": str(args.pickle),
                "input_sha256": digest(args.pickle),
                "smpl_model": str(args.smpl_model),
                "smpl_model_sha256": digest(args.smpl_model),
                "export_model_identity_verified": False,
                "selection": "explicit original sequence numbers"
                if args.sequence_numbers is not None
                else "explicit list indices"
                if args.sequence_indices is not None
                else "first distinct actions in file order",
                "requested_sequence_numbers": args.sequence_numbers,
                "requested_list_indices": args.sequence_indices,
                "script_sha256": digest(__file__),
                "reader_sha256": digest(
                    Path(__file__).resolve().parents[1]
                    / "src/motion_understanding/data/mmfi_smpl.py"
                ),
                "playback_fps_assumption": args.playback_fps,
                "view_yaw_degrees": args.view_yaw_degrees,
                "source_fps": None,
            },
        )
        body_model = load_neutral_smpl(args.smpl_model)
        selected = select_sequences(
            data["sequences"],
            args.sequences,
            args.sequence_indices,
            args.sequence_numbers,
        )
        records = [
            render_sequence(args.output, data["sequences"][i], i, body_model, args)
            for i in selected
        ]
        write_html(args.output, records, False)
    if not args.render_only:
        caption(args.output, records, args)
    save_json(
        args.output / "demo_complete.json",
        {
            "rendered_sequences": len(records),
            "captioned": not args.render_only,
            "sequence_indices": [x["sequence_index"] for x in records],
            "sequence_numbers_1based": [
                x.get("sequence_number_1based") for x in records
            ],
        },
    )
    print(args.output / "index.html", flush=True)


if __name__ == "__main__":
    main()
