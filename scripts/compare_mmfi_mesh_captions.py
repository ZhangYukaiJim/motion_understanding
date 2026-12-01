"""Compare concise VLM captions of predicted and ground-truth SMPL motion fits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from motion_understanding.data.mmfi_smpl import (
    apply_display_camera,
    load_export,
    load_neutral_smpl,
    reconstruct,
    sample_window,
    smpl_parameters,
)
from demo_mmfi_mesh_caption import (
    PROMPTS,
    caption,
    digest,
    save_json,
)


def write_comparison(root, records, captioned):
    sections = []
    for number in dict.fromkeys(r["sequence_number_1based"] for r in records):
        pair = [r for r in records if r["sequence_number_1based"] == number]
        pair.sort(key=lambda r: r["condition"] != "pred")
        panels = []
        for record in pair:
            directory = record["directory"]
            title = (
                "Predicted motion"
                if record["condition"] == "pred"
                else "Ground truth (SMPL fit)"
            )
            text = html.escape(record.get("caption", "Caption pending."))
            panels.append(
                f"<section><h3>{title}</h3><video controls loop muted playsinline "
                f'poster="{directory}/frames/000000.png" src="{directory}/mesh.mp4"></video>'
                f'<p class="caption">{text}</p><details><summary>Sampled images</summary>'
                f'<img src="{directory}/contact_sheet.jpg" alt="Twelve chronological input images">'
                f'<a href="{directory}/record.json">Input and caption record</a></details></section>'
            )
        sections.append(
            f'<article><h2>Sequence {number}</h2><div class="pair">'
            + "".join(panels)
            + '</div><button onclick="playPair(this)">Play / pause both</button></article>'
        )
    (root / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>MM-Fi motion captions: prediction and ground truth</title><style>"
        "body{font:17px/1.5 system-ui;background:#10151d;color:#edf2f8;max-width:1240px;"
        "margin:auto;padding:24px}h1{font-size:30px}article{background:#1b2431;padding:24px;"
        "margin:24px 0;border-radius:14px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px}"
        "video,img{display:block;width:100%}.caption{font-size:21px;min-height:64px}"
        "h3{font-size:19px}a{color:#8fcaff}button{font:inherit;padding:8px 16px;margin-top:16px;"
        "cursor:pointer}@media(max-width:700px){.pair{grid-template-columns:1fr}}</style>"
        "<h1>Motion captions · prediction and ground truth</h1>"
        "<p>First 12 seconds · front view · 10 FPS playback · 12 input images sampled at 1 FPS.</p>"
        "<p>Both captions are generated independently by Qwen3.5-9B. Ground-truth motion "
        "is reconstructed from the exported SMPL fits to ground-truth poses; its caption "
        "is also a model output.</p>"
        + "".join(sections)
        + "<details><summary>Prompt and timing</summary><p>"
        + html.escape(PROMPTS["general"])
        + "</p><p>Sample times: 0–11 seconds on the requested 10 FPS timeline. "
        'Original capture FPS was not exported.</p><a href="comparison.json">Results</a>'
        '</details><script>function playPair(button){const v=[...button.closest("article").querySelectorAll("video")];'
        "if(v.some(x=>!x.paused)){v.forEach(x=>x.pause());}else{"
        "v[1].currentTime=v[0].currentTime;v.forEach(x=>x.play().catch(()=>{}));}}</script></html>"
    )


def contact_sheet(output, indices, times):
    sheet = Image.new("RGB", (960, 792), "#141414")
    draw = ImageDraw.Draw(sheet)
    for slot, (index, timestamp) in enumerate(zip(indices, times)):
        x, y = slot % 4 * 240, slot // 4 * 264
        with Image.open(output / "frames" / f"{index:06d}.png") as im:
            sheet.paste(im.resize((240, 240)), (x, y))
        draw.text((x + 8, y + 242), f"{timestamp:g}s / frame {index}", fill="white")
    sheet.save(output / "contact_sheet.jpg", quality=95)


def render_gt(output, sequence, count, body_model, camera, size):
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "data_preprocessing/src")
    )
    from preprocessing.rendering.mesh_rgb_renderer import (
        MeshRgbRenderer,
        composite_mesh_rgba,
    )

    indices = np.arange(count)
    vertices, joints = reconstruct(body_model, sequence, indices, condition="gt")
    root_error = float(
        np.max(np.abs(joints[:, 0] - sequence["gt_keypoints"][:count, 0]))
    )
    if root_error > 1e-5:
        raise ValueError(
            f"GT pelvis does not align with exported GT joints: {root_error}"
        )
    np.savez_compressed(
        output / "gt_geometry.npz",
        vertices=vertices,
        joints=joints,
        faces=body_model.faces,
        frame_indices=indices,
    )
    transformed = apply_display_camera(vertices, camera)
    intrinsic = np.asarray(camera["intrinsic"], dtype=np.float32)
    projected = transformed @ intrinsic.T
    projected = projected[..., :2] / projected[..., 2:]
    if np.any(projected < 1) or np.any(projected >= size - 1):
        raise ValueError("GT geometry would be clipped by the shared camera")
    background = np.full((size, size, 3), 20, dtype=np.uint8)
    with MeshRgbRenderer(body_model.faces, (size, size), intrinsic) as renderer:
        for i, frame in enumerate(transformed):
            rgba = renderer.render_rgba([frame])
            if not np.any(rgba[..., 3]):
                raise ValueError("Empty GT render")
            Image.fromarray(composite_mesh_rgba(rgba, background)).save(
                output / "frames" / f"{i:06d}.png"
            )
    subprocess.run(
        [
            "/usr/bin/ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-n",
            "-framerate",
            "10",
            "-start_number",
            "0",
            "-i",
            str(output / "frames/%06d.png"),
            "-frames:v",
            str(count),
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
        ],
        check=True,
    )
    return root_error


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pickle", type=Path, required=True)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Completed first-12s, 1-FPS prediction demo",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--smpl-model",
        type=Path,
        default=Path("/opt/data/weights/smpl/SMPL_NEUTRAL.pkl"),
    )
    parser.add_argument(
        "--model", type=Path, default=Path("/data/shared/models/Qwen3.5-9B")
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--resume-prepared",
        action="store_true",
        help="Verify and caption the saved incomplete prediction/GT renders",
    )
    args = parser.parse_args()
    args.prompt_style = "general"
    torch.set_num_threads(4)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    vendor = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if vendor.exists():
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(vendor))
    data = load_export(args.pickle)
    if data["meta"].get("smpl_gender") != "neutral":
        raise ValueError("Need the neutral SMPL export")
    completed = json.loads((args.source / "demo_complete.json").read_text())
    if not completed["captioned"] or completed["sequence_numbers_1based"] != [
        48,
        58,
        116,
    ]:
        raise ValueError("Expected complete source sequences 48, 58, 116")
    source_window = json.loads((args.source / "window_contract.json").read_text())
    source_render = Path(source_window["source"]) / "render_contract.json"
    render_contract = json.loads(source_render.read_text())
    if (
        digest(args.pickle) != render_contract["input_sha256"]
        or digest(args.smpl_model) != render_contract["smpl_model_sha256"]
    ):
        raise ValueError("Source pickle or SMPL model changed")
    if args.resume_prepared:
        if (args.output / "demo_complete.json").exists():
            raise ValueError("This comparison is already complete")
        saved = json.loads((args.output / "comparison_contract.json").read_text())
        if saved["input_sha256"] != digest(args.pickle) or saved[
            "source_prediction_demo"
        ] != str(args.source.resolve()):
            raise ValueError("Prepared input contract differs")
        records = [
            json.loads(p.read_text())
            for p in sorted(args.output.glob("sequence_*/*/record.json"))
        ]
        if {(r["sequence_number_1based"], r["condition"]) for r in records} != {
            (n, c) for n in [48, 58, 116] for c in ["pred", "gt"]
        } or len(records) != 6:
            raise ValueError("Incomplete prediction/GT pairs")
        for record in records:
            output = args.output / record["directory"]
            for index, expected in enumerate(record["all_window_frame_sha256"]):
                if digest(output / "frames" / f"{index:06d}.png") != expected:
                    raise ValueError("Prepared frame changed")
        snapshot = args.output / "source_snapshot"
        resume_sources = args.output / "resume_source_snapshot"
        resume_sources.mkdir(exist_ok=False)
        for p in [
            Path(__file__),
            Path(__file__).with_name("demo_mmfi_mesh_caption.py"),
        ]:
            shutil.copy2(p, resume_sources / p.name)
        save_json(
            args.output / "inference_resume.json",
            {
                "reason": "Initial process terminated with signal 15 before checkpoint receipt or caption outputs",
                "source_code_sha256": {
                    p.name: digest(p) for p in resume_sources.iterdir()
                },
            },
        )
        finish_comparison(args, records, snapshot)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = args.output / "source_snapshot"
    snapshot.mkdir()
    for p in [
        Path(__file__),
        Path(__file__).with_name("demo_mmfi_mesh_caption.py"),
        Path(__file__).resolve().parents[1]
        / "src/motion_understanding/data/mmfi_smpl.py",
        Path(__file__).resolve().parents[1]
        / "data_preprocessing/src/preprocessing/rendering/mesh_rgb_renderer.py",
    ]:
        shutil.copy2(p, snapshot / p.name)
    save_json(
        args.output / "comparison_contract.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input": str(args.pickle),
            "input_sha256": digest(args.pickle),
            "smpl_model_sha256": digest(args.smpl_model),
            "source_prediction_demo": str(args.source.resolve()),
            "window_seconds": [0, 12],
            "end_exclusive": True,
            "playback_fps": 10,
            "sampling_fps": 1,
            "view_yaw_degrees": 180,
            "camera": "exact same saved fixed transform for prediction and GT within each pair",
            "gt_definition": "Exported gt_* SMPL fits to GT poses, not captured surface meshes",
            "export_model_identity_verified": False,
            "source_code_sha256": {p.name: digest(p) for p in snapshot.iterdir()},
        },
    )
    body_model = load_neutral_smpl(args.smpl_model)
    records = []
    for number in [48, 58, 116]:
        sequence = next(
            s for s in data["sequences"] if s["seq_number_1based"] == number
        )
        params = smpl_parameters(sequence, "gt")
        sources = [
            p
            for p in args.source.glob("sequence_*/record.json")
            if json.loads(p.read_text())["sequence_number_1based"] == number
        ]
        if len(sources) != 1:
            raise ValueError("Ambiguous source identity")
        source_path = sources[0]
        source = json.loads(source_path.read_text())
        count, indices, times = sample_window(297, 10, 12, 1)
        if (
            source["seq_idx"] != sequence["seq_idx"]
            or source["num_frames"] != count
            or source["sample_indices"] != indices.tolist()
            or source["sample_timestamps_seconds"] != times
            or source["playback_fps_assumption"] != 10
            or source["camera"]["view_yaw_degrees"] != 180
        ):
            raise ValueError("Source identity, sampling or camera contract differs")
        for condition in ["pred", "gt"]:
            directory = f"sequence_{number:03d}/{condition}"
            output = args.output / directory
            (output / "frames").mkdir(parents=True)
            record = {
                k: source[k]
                for k in [
                    "sequence_index",
                    "sequence_number_1based",
                    "seq_idx",
                    "scene",
                    "subject",
                    "action",
                    "num_frames",
                    "vertex_count",
                    "triangle_count",
                    "camera",
                    "window_seconds",
                    "window_end_exclusive",
                    "playback_fps_assumption",
                    "sampling_fps",
                    "sample_timestamps_seconds",
                    "sample_indices",
                ]
            }
            record.update(
                directory=directory,
                condition=condition,
                source_record_sha256=digest(source_path),
                geometry_source=f"{condition}_* only",
                source_num_frames=297,
                original_translation_preserved=True,
                temporal_smoothing=False,
            )
            if condition == "pred":
                for i, expected in enumerate(source["all_window_frame_sha256"]):
                    src = source_path.parent / "frames" / f"{i:06d}.png"
                    if digest(src) != expected:
                        raise ValueError("Source predicted PNG changed")
                    shutil.copy2(src, output / "frames" / src.name)
                if digest(source_path.parent / "mesh.mp4") != source["video_sha256"]:
                    raise ValueError("Source video changed")
                shutil.copy2(source_path.parent / "mesh.mp4", output / "mesh.mp4")
                record["source_geometry_sha256"] = source["source_geometry_sha256"]
            else:
                with Image.open(source_path.parent / "frames/000000.png") as im:
                    size = im.width
                    if im.height != size:
                        raise ValueError("Expected square source images")
                record["gt_root_joint_max_error"] = render_gt(
                    output, sequence, count, body_model, source["camera"], size
                )
                record["geometry_sha256"] = digest(output / "gt_geometry.npz")
                record["gt_parameter_shapes"] = {
                    k: list(v.shape) for k, v in params.items()
                }
            record.update(
                sample_sha256=[
                    digest(output / "frames" / f"{i:06d}.png") for i in indices
                ],
                all_window_frame_sha256=[
                    digest(output / "frames" / f"{i:06d}.png") for i in range(count)
                ],
                video_sha256=digest(output / "mesh.mp4"),
            )
            if (
                condition == "pred"
                and record["sample_sha256"] != source["sample_sha256"]
            ):
                raise ValueError("Predicted VLM inputs changed")
            contact_sheet(output, indices, times)
            save_json(output / "record.json", record)
            records.append(record)
        print(f"Prepared prediction/GT pair for sequence {number}", flush=True)
    finish_comparison(args, records, snapshot)


def finish_comparison(args, records, snapshot):
    from run_ntu_mesh_token_drop import check_model

    write_comparison(args.output, records, False)
    manifest = json.loads((args.model / "download_manifest.json").read_text())
    for item in manifest["files"]:
        print(f"Verifying model file: {item['path']}", flush=True)
        check_model(args.model, {"files": [item]})
    save_json(
        args.output / "checkpoint_verification.json",
        {
            "repo": manifest["repo"],
            "revision": manifest["revision"],
            "all_manifest_files_sha256_and_size_verified": True,
            "verified_files": len(manifest["files"]),
        },
    )
    caption(args.output, records, args, report_writer=write_comparison)
    save_json(
        args.output / "comparison.json",
        [
            {
                "sequence_number": number,
                **{
                    condition: next(
                        r["caption"]
                        for r in records
                        if r["sequence_number_1based"] == number
                        and r["condition"] == condition
                    )
                    for condition in ["pred", "gt"]
                },
            }
            for number in [48, 58, 116]
        ],
    )
    audits = []
    for record in records:
        output = args.output / record["directory"]
        probe = json.loads(
            subprocess.check_output(
                [
                    "/usr/bin/ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_frames",
                    "-show_entries",
                    "stream=codec_name,width,height,nb_read_frames,r_frame_rate,duration",
                    "-of",
                    "json",
                    str(output / "mesh.mp4"),
                ],
                text=True,
            )
        )["streams"][0]
        if not (
            probe["nb_read_frames"] == "120"
            and probe["r_frame_rate"] == "10/1"
            and float(probe["duration"]) == 12
        ):
            raise ValueError("Invalid preview video")
        if (
            not record["caption"]
            or not record["generated_ids"]
            or len(record["image_grid_thw"]) != 12
        ):
            raise ValueError("Missing caption or input images")
        audits.append(
            {
                "sequence_number": record["sequence_number_1based"],
                "condition": record["condition"],
                "decoded_frames": 120,
                "fps": 10,
                "duration": 12,
                "input_images": 12,
                "caption_words": len(record["caption"].split()),
            }
        )
    save_json(args.output / "final_audit.json", {"passed": True, "records": audits})
    save_json(
        args.output / "demo_complete.json",
        {
            "captioned": True,
            "conditions": ["pred", "gt"],
            "sequence_numbers_1based": [48, 58, 116],
            "fresh_responses": len(records),
        },
    )
    (args.output / "README.txt").write_text(
        "Extract and open index.html to compare motion videos and captions side by side.\n"
        "First 12 seconds, front view, video playback at 10 FPS, model inputs sampled at 1 FPS.\n"
        "GT meshes are reconstructed from exported ground-truth SMPL fits. Both captions are model outputs.\n"
    )
    archive = args.output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for p in sorted(args.output.glob("*")):
            if p.is_file():
                bundle.write(p, p.relative_to(args.output))
        for record in records:
            output = args.output / record["directory"]
            for name in ["mesh.mp4", "record.json", "caption.txt", "contact_sheet.jpg"]:
                p = output / name
                bundle.write(p, p.relative_to(args.output))
            for i in record["sample_indices"]:
                p = output / "frames" / f"{i:06d}.png"
                bundle.write(p, p.relative_to(args.output))
        for p in snapshot.iterdir():
            bundle.write(p, p.relative_to(args.output))
    print(args.output / "index.html", flush=True)
    print(archive, flush=True)


if __name__ == "__main__":
    main()
