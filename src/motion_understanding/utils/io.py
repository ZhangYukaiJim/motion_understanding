from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image


def load_json(path: str | Path) -> dict[str, Any]:
    file_path = Path(path).expanduser().resolve()
    with file_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {file_path}")
    return payload


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path).expanduser().resolve()
    if manifest_path.is_dir():
        manifest_path = manifest_path / "manifest.json"
    return load_json(manifest_path)


def resolve_dataset_root(manifest_path: str | Path) -> Path:
    manifest = load_manifest(manifest_path)
    output_root = manifest.get("output_root")
    if not output_root:
        raise KeyError(f"Manifest at {manifest_path} does not define output_root")
    return Path(output_root).expanduser().resolve()


def load_rgb_image(path: str | Path) -> Image.Image:
    file_path = Path(path).expanduser().resolve()
    with Image.open(file_path) as image:
        image.load()
        return image.convert("RGB")
