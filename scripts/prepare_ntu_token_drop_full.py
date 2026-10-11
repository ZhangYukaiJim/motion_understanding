"""Copy and checksum the original 3291-clip Direct test renders from d2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    validate_manifest,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


def run(args):
    root = args.root
    reference = root / "source_reference"
    manifest_path = reference / "manifest.json"
    base = json.loads((args.pilot_root / "source_contract.json").read_text())
    if file_hash(manifest_path) != base["source_manifest_sha256"]:
        raise ValueError("Source manifest has changed since the Direct experiment")
    manifest = json.loads(manifest_path.read_text())
    clips = validate_manifest(manifest)
    contract = json.loads((reference / "direct" / "contract.json").read_text())
    if (
        contract["prompt"] != base["direct_contract"]["prompt"]
        or contract["source_manifest_sha256"] != base["source_manifest_sha256"]
    ):
        raise ValueError("Historical Direct contract mismatch")
    historical = [
        json.loads(line)
        for line in (reference / "direct" / "predictions.jsonl")
        .read_text()
        .splitlines()
    ]
    by_id = {r["sequence_id"]: r for r in historical}
    if len(by_id) != 3291 or set(by_id) != {c["sequence_id"] for c in clips}:
        raise ValueError("Historical test predictions and manifest differ")
    if sum(r["correct"] for r in historical) != 2434:
        raise ValueError("The historical Direct reference is not 2434/3291")
    paths = []
    for clip in clips:
        if by_id[clip["sequence_id"]]["source_frame_indices"] != clip["frame_indices"]:
            raise ValueError("Historical Direct used different sampled frames")
        paths.extend(
            str(
                Path(frame["condition_paths"]["mesh_only"]).relative_to(
                    args.remote_root
                )
            )
            for frame in clip["frames"]
        )
    file_list = reference / "mesh_files.txt"
    file_list.write_text("\n".join(paths) + "\n")
    atomic_json(
        root / "transfer_status.json", {"state": "hashing_source", "frames": len(paths)}
    )
    hash_path = reference / "frame_inventory.json"
    if not hash_path.exists():
        remote_code = (
            "import hashlib,json; from pathlib import Path; from PIL import Image\n"
            f"root=Path({str(args.remote_root)!r})\n"
            "m=json.loads((root/'manifest.json').read_text())\n"
            "items=[]\n"
            "for clip in m['clips']:\n"
            " for frame in clip['frames']:\n"
            "  p=Path(frame['condition_paths']['mesh_only'])\n"
            "  with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()\n"
            "  with Image.open(p) as im: blank=im.convert('RGB').getbbox() is None\n"
            "  items.append({'path':str(p.relative_to(root)),'size':p.stat().st_size,'sha256':digest,'blank':blank})\n"
            "print(json.dumps(items))\n"
        )
        partial = hash_path.with_suffix(".partial")
        with partial.open("w") as handle:
            subprocess.run(
                shlex.split(args.ssh) + [args.host, "python3 -"],
                input=remote_code,
                text=True,
                stdout=handle,
                check=True,
            )
        partial.rename(hash_path)
    inventory = json.loads(hash_path.read_text())
    if len(inventory) != len(paths) or {r["path"] for r in inventory} != set(paths):
        raise ValueError("Remote frame inventory differs from the original manifest")
    blank = [r["path"] for r in inventory if r["blank"]]
    if blank:
        atomic_json(root / "blank_frames.json", blank)
        print(
            f"Preserve {len(blank)} original blank frames; dropped vision segments have length zero",
            flush=True,
        )
    destination = root / "source_artifacts"
    destination.mkdir(exist_ok=True)
    atomic_json(
        root / "transfer_status.json",
        {
            "state": "copying",
            "frames": len(paths),
            "bytes": sum(r["size"] for r in inventory),
        },
    )
    subprocess.run(
        [
            "rsync",
            "-a",
            "--no-owner",
            "--no-group",
            "--partial",
            "--partial-dir=.rsync-partial",
            "--protect-args",
            "--timeout=120",
            "--stats",
            "--files-from",
            str(file_list),
            "-e",
            args.ssh,
            f"{args.host}:{args.remote_root}/",
            str(destination) + "/",
        ],
        check=True,
    )
    atomic_json(
        root / "transfer_status.json",
        {"state": "verifying_local", "frames": len(paths)},
    )
    for item in inventory:
        path = destination / item["path"]
        if path.stat().st_size != item["size"] or file_hash(path) != item["sha256"]:
            raise ValueError(f"Copied frame mismatch: {path}")
    atomic_json(
        root / "source_contract.json",
        {
            "source_host": args.host,
            "source_manifest": str(manifest_path.resolve()),
            "source_manifest_sha256": file_hash(manifest_path),
            "frames": len(paths),
            "clips": len(clips),
            "inventory_sha256": file_hash(hash_path),
            "direct_contract": contract,
            "direct_predictions_sha256": file_hash(
                reference / "direct" / "predictions.jsonl"
            ),
            "historical_correct": 2434,
            "historical_total": 3291,
            "hf_model_manifest": base["hf_model_manifest"],
            "action_labels": manifest["action_labels"],
            "remote_source_retained": True,
            "blank_frames": len(blank),
            "blank_frame_contract": "keep clips and frame boundary text; drop every visual token of black frames",
        },
    )
    atomic_json(
        root / "transfer_status.json",
        {
            "state": "complete",
            "frames": len(paths),
            "clips": len(clips),
            "checksums": "all passed",
        },
    )
    print(
        f"Verified {len(paths)} original mesh frames for {len(clips)} test clips",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--host", default="mtrec-4090d-2-cf")
    parser.add_argument(
        "--remote-root",
        type=Path,
        default=Path("/data/yzhanghe/ntu_rgbd_60_full_benchmark"),
    )
    parser.add_argument("--ssh", default="ssh -T -o BatchMode=yes -o ConnectTimeout=15")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
