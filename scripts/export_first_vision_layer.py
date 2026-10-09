"""Export only pretrained inputs and block zero from a sharded VLM checkpoint.

Uses the standard library so it can run on a source host without its model env.
Tensor bytes are copied unchanged; this is not a new or converted checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct


PREFIXES = {
    "gemma3": ("vision_tower.vision_model.embeddings.",
               "vision_tower.vision_model.encoder.layers.0.",
               "model.vision_tower.vision_model.embeddings.",
               "model.vision_tower.vision_model.encoder.layers.0."),
    "qwen35": ("model.visual.patch_embed.", "model.visual.pos_embed.",
               "model.visual.blocks.0."),
}


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def export(source: Path, output: Path, model: str, repo: str, revision: str) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    index = source / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    selected = {k: v for k, v in weight_map.items() if k.startswith(PREFIXES[model])}
    if not selected:
        raise ValueError("No first-layer vision tensors found")
    shard_headers = {}
    for shard in sorted(set(selected.values())):
        with (source / shard).open("rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            shard_headers[shard] = (8 + length, json.loads(handle.read(length)))
    header, offset = {}, 0
    for name, shard in selected.items():
        metadata = dict(shard_headers[shard][1][name])
        start, end = metadata["data_offsets"]
        metadata["data_offsets"] = [offset, offset + end - start]
        header[name] = metadata
        offset += end - start
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    destination = output / "first_layer.safetensors"
    with destination.open("wb") as target:
        target.write(struct.pack("<Q", len(header_bytes)))
        target.write(header_bytes)
        for name, shard in selected.items():
            data_start, source_header = shard_headers[shard]
            start, end = source_header[name]["data_offsets"]
            with (source / shard).open("rb") as handle:
                handle.seek(data_start + start)
                remaining = end - start
                while remaining:
                    block = handle.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise ValueError(f"Truncated source tensor: {name}")
                    target.write(block)
                    remaining -= len(block)
    files = ["config.json", "preprocessor_config.json", "video_preprocessor_config.json"]
    for name in files:
        if (source / name).exists():
            shutil.copyfile(source / name, output / name)
    receipt = {
        "model": model, "repo": repo, "revision": revision,
        "source": str(source), "scope": "pretrained vision inputs and block zero only",
        "source_index_sha256": file_hash(index), "tensors": list(selected),
        "files": {p.name: file_hash(p) for p in output.iterdir() if p.is_file()},
        "tensor_bytes": offset,
    }
    (output / "export.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=PREFIXES, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    receipt = export(args.source, args.output, args.model, args.repo, args.revision)
    print(json.dumps({k: receipt[k] for k in ("repo", "revision", "tensor_bytes")}))


if __name__ == "__main__":
    main()
