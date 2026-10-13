"""Download and hash a pinned Qwen3.5 checkpoint for mesh accuracy experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from motion_understanding.utils.mesh_experiment import atomic_json, file_hash

REVISIONS = {
    "35B-A3B": "59d61f3ce65a6d9863b86d2e96597125219dc754",
    "9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=REVISIONS, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    repo = f"Qwen/Qwen3.5-{args.size}"
    revision = REVISIONS[args.size]
    snapshot_download(
        repo,
        revision=revision,
        local_dir=args.model_path,
        max_workers=4,
        ignore_patterns=[".gitattributes", "README.md"],
    )
    upstream = {
        r.rfilename: r
        for r in HfApi()
        .model_info(repo, revision=revision, files_metadata=True)
        .siblings
    }
    files = []
    for path in sorted(args.model_path.iterdir()):
        if not path.is_file():
            continue
        remote = upstream[path.name]
        item = {
            "path": path.name,
            "size": path.stat().st_size,
            "sha256": file_hash(path),
        }
        if item["size"] != remote.size or (
            remote.lfs and item["sha256"] != remote.lfs.sha256
        ):
            raise ValueError(f"Upstream checkpoint size/checksum differs: {path}")
        files.append(item)
    index = json.loads(
        (args.model_path / "model.safetensors.index.json").read_text()
    )
    if not set(index["weight_map"].values()) <= {r["path"] for r in files}:
        raise ValueError("Checkpoint shards incomplete")
    atomic_json(args.manifest, {"repo": repo, "revision": revision, "files": files})
    print(f"Pinned checkpoint and upstream LFS checksums verified: {repo}")


if __name__ == "__main__":
    main()
