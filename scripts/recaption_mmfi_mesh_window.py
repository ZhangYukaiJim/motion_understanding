"""Caption a temporal window of saved MM-Fi mesh renders at a fixed sample rate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw

from motion_understanding.data.mmfi_smpl import sample_window


def main():
    from demo_mmfi_mesh_caption import caption, digest, save_json, write_html
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sequence-numbers", type=int, nargs="+", default=[48, 58, 116]
    )
    parser.add_argument("--duration-seconds", type=float, default=12)
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument(
        "--model", type=Path, default=Path("/data/shared/models/Qwen3.5-9B")
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--prompt-style", choices=["general", "detailed"], default="general"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    completed = json.loads((args.source / "demo_complete.json").read_text())
    if not completed["captioned"]:
        raise ValueError("Source demo is incomplete")
    if len(set(args.sequence_numbers)) != len(args.sequence_numbers):
        raise ValueError("Sequence numbers must be unique")
    available = [
        json.loads(p.read_text())
        for p in sorted(args.source.glob("sequence_*/record.json"))
    ]
    selected = []
    for number in args.sequence_numbers:
        matches = [r for r in available if r["sequence_number_1based"] == number]
        if len(matches) != 1:
            raise ValueError(f"Sequence {number}: expected one source record")
        source_record = matches[0]
        count, indices, times = sample_window(
            source_record["num_frames"],
            source_record["playback_fps_assumption"],
            args.duration_seconds,
            args.sample_fps,
        )
        # The shared caption demo currently promises twelve images per request.
        if len(indices) != 12:
            raise ValueError(
                "This caption runner requires exactly twelve sampled images"
            )
        selected.append((source_record, count, indices, times))
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = args.output / "source_snapshot"
    snapshot.mkdir()
    for p in [
        Path(__file__),
        Path(__file__).with_name("demo_mmfi_mesh_caption.py"),
        Path(__file__).resolve().parents[1]
        / "src/motion_understanding/data/mmfi_smpl.py",
    ]:
        shutil.copy2(p, snapshot / p.name)
    save_json(
        args.output / "window_contract.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source": str(args.source.resolve()),
            "source_render_contract_sha256": digest(
                args.source / "render_contract.json"
            ),
            "source_completion_sha256": digest(args.source / "demo_complete.json"),
            "requested_sequence_numbers": args.sequence_numbers,
            "window_seconds": [0, args.duration_seconds],
            "end_exclusive": True,
            "sampling_fps": args.sample_fps,
            "time_basis": "existing rendered video playback FPS",
            "source_fps": None,
            "camera": "unchanged source front-view renders",
            "source_code_sha256": {p.name: digest(p) for p in snapshot.iterdir()},
        },
    )
    records = []
    for source_record, count, indices, times in selected:
        source_dir = args.source / source_record["directory"]
        out = args.output / source_record["directory"]
        frames = out / "frames"
        frames.mkdir(parents=True)
        hashes = []
        for i in range(count):
            source_frame = source_dir / "frames" / f"{i:06d}.png"
            target = frames / source_frame.name
            shutil.copy2(source_frame, target)
            checksum = digest(source_frame)
            if digest(target) != checksum:
                raise ValueError("Copied render differs from the source")
            hashes.append(checksum)
        # The preview shows the whole twelve-second window at the existing 10 FPS.
        subprocess.run(
            [
                "/usr/bin/ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-n",
                "-framerate",
                str(source_record["playback_fps_assumption"]),
                "-start_number",
                "0",
                "-i",
                str(frames / "%06d.png"),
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
                str(out / "mesh.mp4"),
            ],
            check=True,
        )
        sheet = Image.new("RGB", (960, 792), "#141414")
        draw = ImageDraw.Draw(sheet)
        for slot, (index, timestamp) in enumerate(zip(indices, times)):
            x, y = slot % 4 * 240, slot // 4 * 264
            with Image.open(frames / f"{index:06d}.png") as im:
                sheet.paste(im.resize((240, 240)), (x, y))
            draw.text((x + 8, y + 242), f"{timestamp:g}s / frame {index}", fill="white")
        sheet.save(out / "contact_sheet.jpg", quality=95)
        record = {
            k: v
            for k, v in source_record.items()
            if k
            not in {
                "caption",
                "generated_ids",
                "input_token_count",
                "image_grid_thw",
                "elapsed_seconds",
                "sample_sha256",
                "sample_indices",
                "video_sha256",
                "geometry_sha256",
            }
        }
        record.update(
            num_frames=count,
            source_num_frames=source_record["num_frames"],
            source_directory=str(source_dir.resolve()),
            source_record_sha256=digest(source_dir / "record.json"),
            source_geometry_sha256=source_record["geometry_sha256"],
            window_seconds=[0, args.duration_seconds],
            window_end_exclusive=True,
            sampling_fps=args.sample_fps,
            sample_timestamps_seconds=times,
            sample_indices=indices.tolist(),
            sample_sha256=[hashes[i] for i in indices],
            all_window_frame_sha256=hashes,
            video_sha256=digest(out / "mesh.mp4"),
        )
        save_json(out / "record.json", record)
        records.append(record)
    write_html(args.output, records, False)
    caption(args.output, records, args)
    # Add the temporal contract without changing the prompt or generation settings.
    contract_path = args.output / "caption_contract.json"
    contract = json.loads(contract_path.read_text())
    contract.update(
        window_seconds=[0, args.duration_seconds],
        window_end_exclusive=True,
        sampling_fps=args.sample_fps,
        sample_timestamps_seconds=selected[0][3],
    )
    save_json(contract_path, contract)
    save_json(
        args.output / "demo_complete.json",
        {
            "captioned": True,
            "sequence_numbers_1based": args.sequence_numbers,
            "window_seconds": [0, args.duration_seconds],
            "sampling_fps": args.sample_fps,
        },
    )
    print(args.output / "index.html", flush=True)


if __name__ == "__main__":
    main()
