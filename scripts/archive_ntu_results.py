"""Create an independent, read-only snapshot before extending an NTU experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone


def archive(source: Path, destination: Path, repo: Path) -> dict:
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists() or source == destination or source in destination.parents:
        raise ValueError(
            f"Archive must be a new directory outside its source: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Reflinks are independent copies; never use hardlinks for immutable baselines.
    subprocess.run(
        ["cp", "-a", "--reflink=auto", str(source), str(destination)], check=True
    )
    checksums = {}
    for pattern in ("*.json", "predictions*.jsonl", "benchmark/*", "report/index.html"):
        for path in sorted(destination.glob(pattern)):
            if path.is_file():
                with path.open("rb") as handle:
                    checksums[str(path.relative_to(destination))] = hashlib.file_digest(
                        handle, "sha256"
                    ).hexdigest()
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "archive": str(destination),
        "git_commit": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "copy_mode": "independent_reflink_or_copy",
        "note": "Original absolute source paths remain in JSON metadata. Report media is copied and self-contained.",
        "sha256": checksums,
    }
    (destination / "ARCHIVE.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for root, dirs, files in os.walk(destination):
        for name in [*files, *dirs]:
            path = Path(root) / name
            if not path.is_symlink():
                path.chmod(path.stat().st_mode & ~0o222)
    destination.chmod(destination.stat().st_mode & ~0o222)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            archive(args.source, args.destination, Path(__file__).resolve().parents[1]),
            indent=2,
        )
    )
