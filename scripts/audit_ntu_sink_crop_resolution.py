"""Separate crop-induced foreground resolution changes from attention-sink effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor

from motion_understanding.inference.qwen_mesh_token_conditions import crop_mesh_images
from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    select_test_mesh_groups,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from evaluate_ntu_mesh_token_drop_full import original_test_images


def run(args):
    config = json.loads(args.config.read_text())
    root, source_root = Path(config["output_root"]), Path(config["source_root"])
    source = json.loads((source_root / "source_contract.json").read_text())
    split = json.loads((root / "split.json").read_text())
    clips = json.loads(Path(source["source_manifest"]).read_text())["clips"]
    processor = AutoProcessor.from_pretrained(
        config["model_path"], local_files_only=True
    )
    torch.set_num_threads(2)
    rows = []
    for clip in clips:
        if clip["sequence_id"] not in split["diagnostic"]:
            continue
        images, hashes = original_test_images(source_root, clip)
        crops, boxes = crop_mesh_images(images)
        row = {
            "sequence_id": clip["sequence_id"],
            "hashes": hashes,
            "crop_boxes": boxes,
        }
        for name, current in (("full", images), ("crop", crops)):
            data = processor.image_processor(
                images=current, return_tensors="pt", min_pixels=4096, max_pixels=200704
            )
            plan = select_test_mesh_groups(
                data["pixel_values"], data["image_grid_thw"], drop=False
            )
            row[name] = {
                "grid": data["image_grid_thw"].tolist(),
                "all_groups": plan.merged_keep.numel(),
                "mesh_groups": int(plan.group_mesh.sum()),
                "mesh_groups_per_frame": [
                    int(p.sum())
                    for p in plan.group_mesh.split([n // 4 for n in plan.raw_lengths])
                ],
            }
        rows.append(row)
    if len(rows) != len(split["diagnostic"]):
        raise ValueError("Diagnostic inventory is incomplete")
    summary = {
        "clips": len(rows),
        "scope": "same 24 unlabeled attention-diagnostic clips, CPU native image processor; geometry/resolution audit, not accuracy or speed",
        "script_sha256": file_hash(Path(__file__)),
        "source_manifest_sha256": source["source_manifest_sha256"],
        "rows": rows,
    }
    for condition in ("full", "crop"):
        summary[condition] = {
            "mean_all_groups": float(
                np.mean([r[condition]["all_groups"] for r in rows])
            ),
            "mean_mesh_groups": float(
                np.mean([r[condition]["mesh_groups"] for r in rows])
            ),
        }
    summary["foreground_group_ratio_crop_over_full"] = (
        summary["crop"]["mean_mesh_groups"] / summary["full"]["mean_mesh_groups"]
    )
    atomic_json(root / "crop_resolution_audit.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(parser.parse_args())
