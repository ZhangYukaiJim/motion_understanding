"""Independent PIL bounding-box/hash audit of every original NTU mesh frame."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    validate_manifest,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


def audit(args):
    root = args.root
    source = json.loads((root / "source_contract.json").read_text())
    manifest_file = Path(source["source_manifest"])
    if file_hash(manifest_file) != source["source_manifest_sha256"]:
        raise ValueError("Original manifest changed")
    clips = validate_manifest(json.loads(manifest_file.read_text()))
    inventory_file = root / "source_reference" / "frame_inventory.json"
    if file_hash(inventory_file) != source["inventory_sha256"]:
        raise ValueError("Original inventory changed")
    inventory = {r["path"]: r for r in json.loads(inventory_file.read_text())}
    destination = root / "conditions_input_audit.jsonl"
    temporary = destination.with_suffix(".partial")
    frames, blank, affected = 0, 0, set()
    with temporary.open("w") as handle:
        for i, clip in enumerate(clips):
            metadata = []
            for frame in clip["frames"]:
                relative = Path(frame["condition_paths"]["mesh_only"]).relative_to(
                    "/data/yzhanghe/ntu_rgbd_60_full_benchmark"
                )
                file = root / "source_artifacts" / relative
                digest = file_hash(file)
                if digest != inventory[str(relative)]["sha256"]:
                    raise ValueError(f"Input frame hash differs: {file}")
                with Image.open(file) as original:
                    image = original.convert("RGB")
                    # PIL's band-union bbox is independent of the NumPy crop path.
                    bbox = image.getbbox()
                    is_blank = bbox is None
                    if is_blank:
                        bbox = (0, 0, image.width, image.height)
                        blank += 1
                        affected.add(clip["sequence_id"])
                    metadata.append(
                        {
                            "bbox_xyxy": bbox,
                            "source_size": image.size,
                            "crop_size": (bbox[2] - bbox[0], bbox[3] - bbox[1]),
                            "blank": is_blank,
                        }
                    )
                    image.close()
                frames += 1
            handle.write(
                json.dumps(
                    {
                        "sequence_id": clip["sequence_id"],
                        "source_frame_indices": clip["frame_indices"],
                        "crop_metadata": metadata,
                    }
                )
                + "\n"
            )
            if (i + 1) % 250 == 0:
                print(f"Audited {i + 1}/3291 clips", flush=True)
    if frames != 39492 or blank != 198 or len(affected) != 46:
        raise ValueError("Original frame/blank inventory differs")
    temporary.replace(destination)
    atomic_json(
        root / "conditions_input_audit.json",
        {
            "state": "complete",
            "original_clips": len(clips),
            "original_frame_hashes_verified": frames,
            "blank_frames": blank,
            "affected_clips": len(affected),
            "source_manifest_sha256": source["source_manifest_sha256"],
            "source_inventory_sha256": source["inventory_sha256"],
            "audit_jsonl_sha256": file_hash(destination),
            "audit_source_sha256": file_hash(Path(__file__)),
        },
    )
    print("COMPLETE input hashes and independent crop boxes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
