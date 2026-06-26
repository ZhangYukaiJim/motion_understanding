#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


REQUIRED_RECORD_KEYS = ("response", "references", "metrics", "video_id", "frame_index", "person_index", "metadata")
REQUIRED_METADATA_PATHS = ("frame_path", "background_path", "depth_path")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render existing caption-eval JSONL outputs into a static HTML sample directory."
    )
    parser.add_argument("--caption-jsonl", required=True, type=Path, help="Caption-eval JSONL file to render.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for index.html, assets, and predictions.")
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional aggregate caption metrics JSON.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path to include in metadata.")
    parser.add_argument("--max-samples", type=int, default=20, help="Maximum number of records to render.")
    parser.add_argument("--title", type=str, default="Caption samples", help="HTML page title.")
    parser.add_argument(
        "--depth-max-meters",
        type=float,
        default=10.0,
        help="Depth value that maps to white in rendered depth PNGs.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing non-empty output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    render_caption_demo(
        caption_jsonl=args.caption_jsonl,
        output_dir=args.output_dir,
        metrics_json=args.metrics_json,
        checkpoint=args.checkpoint,
        max_samples=args.max_samples,
        title=args.title,
        depth_max_meters=args.depth_max_meters,
        overwrite=args.overwrite,
    )


def render_caption_demo(
    *,
    caption_jsonl: str | Path,
    output_dir: str | Path,
    metrics_json: str | Path | None = None,
    checkpoint: str | None = None,
    max_samples: int = 20,
    title: str = "Caption samples",
    depth_max_meters: float = 10.0,
    overwrite: bool = False,
) -> dict[str, Any]:
    caption_path = Path(caption_jsonl).expanduser().resolve()
    output_path = Path(output_dir).expanduser().resolve()
    metrics_path = Path(metrics_json).expanduser().resolve() if metrics_json is not None else None

    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples}")
    if depth_max_meters <= 0.0:
        raise ValueError(f"depth_max_meters must be positive, got {depth_max_meters}")
    if not caption_path.exists():
        raise FileNotFoundError(f"Caption JSONL not found: {caption_path}")
    metrics_payload = _load_metrics_payload(metrics_path)
    records = _load_caption_records(caption_path, max_samples=max_samples)
    _prepare_output_dir(output_path, overwrite=overwrite)

    assets_dir = output_path / "assets"
    predictions_dir = output_path / "predictions"
    assets_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    used_stems: set[str] = set()
    cards: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        stem = _unique_stem(_sample_stem(record, index=index), used_stems)
        metadata = record["metadata"]
        original_rel = Path("assets") / f"{stem}_original.jpg"
        background_rel = Path("assets") / f"{stem}_background.jpg"
        depth_rel = Path("assets") / f"{stem}_depth.png"
        prediction_rel = Path("predictions") / f"{stem}.json"

        _save_rgb_jpeg(Path(metadata["frame_path"]), output_path / original_rel)
        _save_rgb_jpeg(Path(metadata["background_path"]), output_path / background_rel)
        _save_depth_png(Path(metadata["depth_path"]), output_path / depth_rel, depth_max_meters=depth_max_meters)

        prediction_payload = {
            "caption": record["response"],
            "response": record["response"],
            "references": record["references"],
            "metrics": record["metrics"],
            "sample_id": record.get("sample_id"),
            "sequence_id": record.get("sequence_id"),
            "video_id": record["video_id"],
            "frame_index": record["frame_index"],
            "person_index": record["person_index"],
            "prompt": record.get("prompt"),
            "mode": record.get("mode"),
            "metadata": metadata,
            "checkpoint": checkpoint,
            "source_jsonl": str(caption_path),
        }
        (output_path / prediction_rel).write_text(
            json.dumps(prediction_payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

        cards.append(
            {
                "record": record,
                "stem": stem,
                "original": original_rel.as_posix(),
                "background": background_rel.as_posix(),
                "depth": depth_rel.as_posix(),
                "prediction": prediction_rel.as_posix(),
            }
        )

    html = _render_html(
        title=title,
        caption_jsonl=caption_path,
        metrics_json=metrics_path,
        metrics_payload=metrics_payload,
        checkpoint=checkpoint,
        sample_count=len(cards),
        cards=cards,
    )
    (output_path / "index.html").write_text(html, encoding="utf-8")
    return {
        "output_dir": str(output_path),
        "index_html": str(output_path / "index.html"),
        "num_samples": len(cards),
    }


def _prepare_output_dir(output_dir: Path, *, overwrite: bool) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Output path exists and is not a directory: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output directory is not empty; pass --overwrite to replace it: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def _load_caption_records(caption_jsonl: Path, *, max_samples: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with caption_jsonl.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {caption_jsonl}:{line_number}: {exc.msg}") from exc
            records.append(_validate_record(payload, source=caption_jsonl, line_number=line_number))
            if len(records) >= max_samples:
                break
    if not records:
        raise ValueError(f"Caption JSONL contains no records: {caption_jsonl}")
    return records


def _validate_record(payload: Any, *, source: Path, line_number: int) -> dict[str, Any]:
    location = f"{source}:{line_number}"
    if not isinstance(payload, dict):
        raise ValueError(f"Caption record at {location} must be a JSON object")
    missing = [key for key in REQUIRED_RECORD_KEYS if key not in payload]
    if missing:
        raise ValueError(f"Caption record at {location} is missing required keys: {missing}")
    if not isinstance(payload["response"], str):
        raise ValueError(f"Caption record at {location} has non-string response")
    if not _is_string_sequence(payload["references"]):
        raise ValueError(f"Caption record at {location} references must be a list of strings")
    if not isinstance(payload["metrics"], dict):
        raise ValueError(f"Caption record at {location} metrics must be an object")
    if not isinstance(payload["video_id"], str):
        raise ValueError(f"Caption record at {location} video_id must be a string")
    for key in ("frame_index", "person_index"):
        if isinstance(payload[key], bool):
            raise ValueError(f"Caption record at {location} {key} must be an integer")
        try:
            payload[key] = int(payload[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Caption record at {location} {key} must be an integer") from exc
    metadata = payload["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError(f"Caption record at {location} metadata must be an object")
    missing_metadata = [key for key in REQUIRED_METADATA_PATHS if key not in metadata]
    if missing_metadata:
        raise ValueError(f"Caption record at {location} metadata is missing required paths: {missing_metadata}")
    for key in REQUIRED_METADATA_PATHS:
        value = metadata[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"Caption record at {location} metadata.{key} must be a non-empty string path")
        resolved = Path(value).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Caption record at {location} references missing metadata.{key}: {resolved}")
        metadata[key] = str(resolved)
    if payload.get("sequence_id") is not None:
        payload["sequence_id"] = str(payload["sequence_id"])
    if payload.get("sample_id") is not None:
        payload["sample_id"] = str(payload["sample_id"])
    if payload.get("prompt") is not None:
        payload["prompt"] = str(payload["prompt"])
    if payload.get("mode") is not None:
        payload["mode"] = str(payload["mode"])
    return payload


def _load_metrics_payload(metrics_json: Path | None) -> dict[str, Any] | None:
    if metrics_json is None:
        return None
    if not metrics_json.exists():
        raise FileNotFoundError(f"Metrics JSON not found: {metrics_json}")
    with metrics_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Metrics JSON must contain an object: {metrics_json}")
    return payload


def _save_rgb_jpeg(source: Path, destination: Path) -> None:
    source_path = source.expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Source image not found: {source_path}")
    with Image.open(source_path) as image:
        image.convert("RGB").save(destination, format="JPEG", quality=95)


def _save_depth_png(source: Path, destination: Path, *, depth_max_meters: float) -> None:
    source_path = source.expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Depth artifact not found: {source_path}")
    with np.load(source_path, allow_pickle=False) as depth_npz:
        missing_keys = sorted({"depth", "mask"}.difference(depth_npz.files))
        if missing_keys:
            raise KeyError(f"Depth artifact {source_path} is missing keys: {missing_keys}")
        depth = np.asarray(depth_npz["depth"], dtype=np.float32)
        mask = np.asarray(depth_npz["mask"], dtype=np.float32)
    if depth.shape != mask.shape:
        raise ValueError(f"Depth and mask shapes must match in {source_path}: {depth.shape} vs {mask.shape}")
    if depth.ndim != 2:
        raise ValueError(f"Depth artifact {source_path} must contain 2D depth and mask arrays")
    normalized = np.clip(depth, 0.0, depth_max_meters) / float(depth_max_meters)
    normalized = normalized * np.clip(mask, 0.0, 1.0)
    image = Image.fromarray(np.round(normalized * 255.0).astype(np.uint8), mode="L")
    image.save(destination, format="PNG")


def _sample_stem(record: Mapping[str, Any], *, index: int) -> str:
    if record.get("sample_id"):
        raw = str(record["sample_id"])
    else:
        sequence = str(record.get("sequence_id") or "sample")
        raw = f"{sequence}/{record['video_id']}/{int(record['frame_index']):06d}/person_{int(record['person_index'])}"
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "__", raw).strip("._-")
    return sanitized or f"sample_{index:04d}"


def _unique_stem(stem: str, used_stems: set[str]) -> str:
    candidate = stem
    suffix = 1
    while candidate in used_stems:
        suffix += 1
        candidate = f"{stem}_{suffix}"
    used_stems.add(candidate)
    return candidate


def _render_html(
    *,
    title: str,
    caption_jsonl: Path,
    metrics_json: Path | None,
    metrics_payload: Mapping[str, Any] | None,
    checkpoint: str | None,
    sample_count: int,
    cards: Sequence[Mapping[str, Any]],
) -> str:
    card_html = "\n".join(_render_card(card) for card in cards)
    summary_rows = [
        ("Source JSONL", str(caption_jsonl)),
        ("Rendered samples", str(sample_count)),
    ]
    if metrics_json is not None:
        summary_rows.append(("Metrics JSON", str(metrics_json)))
    if checkpoint is not None:
        summary_rows.append(("Checkpoint", checkpoint))
    if metrics_payload is not None:
        summary_rows.append(("Metrics summary", _format_metrics_summary(metrics_payload)))
    summary_html = "\n".join(
        f'      <div><span class="summary-label">{escape(label)}</span>{escape(value)}</div>' for label, value in summary_rows
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{escape(title)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #fafafa; color: #222; }}
    h1 {{ margin-bottom: 8px; }}
    .sub {{ margin-bottom: 24px; color: #555; line-height: 1.5; }}
    .summary-label {{ display: inline-block; min-width: 130px; font-weight: 700; color: #333; }}
    .card {{ background: white; border: 1px solid #ddd; border-radius: 10px; padding: 16px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
    .meta {{ font-weight: 700; margin-bottom: 8px; }}
    .caption-block {{ margin-bottom: 10px; }}
    .label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: #666; margin-bottom: 4px; }}
    .caption, .reference {{ font-size: 16px; line-height: 1.5; white-space: pre-wrap; }}
    .reference {{ color: #444; }}
    .metrics {{ font-size: 13px; color: #555; margin-bottom: 10px; }}
    .grid {{ display: grid; grid-template-columns: repeat(3, minmax(220px, 1fr)); gap: 16px; margin-top: 14px; }}
    figure {{ margin: 0; }}
    img {{ width: 100%; height: auto; border: 1px solid #ccc; border-radius: 6px; background: #111; }}
    figcaption {{ margin-top: 6px; font-size: 13px; color: #555; }}
    .json {{ margin-top: 12px; font-size: 12px; color: #666; }}
    @media (max-width: 760px) {{ .grid {{ grid-template-columns: 1fr; }} .summary-label {{ display: block; }} }}
  </style>
</head>
<body>
  <h1>{escape(title)}</h1>
  <div class="sub">
{summary_html}
  </div>
{card_html}
</body>
</html>
"""


def _render_card(card: Mapping[str, Any]) -> str:
    record = card["record"]
    meta_label = _card_meta_label(record)
    references = "\n".join(record["references"]) if record["references"] else "N/A"
    metrics_html = ""
    if record["metrics"]:
        metrics_html = f"""          <div class="metrics"><span class="label">Sample metrics</span>{escape(_format_metrics_summary(record["metrics"]))}</div>
"""
    return f"""        <div class="card">
          <div class="meta">{escape(meta_label)}</div>
          <div class="caption-block"><div class="label">Generated caption</div><div class="caption">{escape(record["response"])}</div></div>
          <div class="caption-block"><div class="label">Reference caption</div><div class="reference">{escape(references)}</div></div>
{metrics_html}          <div class="grid">
            <figure><img src="{escape(card["original"])}" alt="original"><figcaption>Original image</figcaption></figure>
            <figure><img src="{escape(card["background"])}" alt="background"><figcaption>Background image</figcaption></figure>
            <figure><img src="{escape(card["depth"])}" alt="depth"><figcaption>Human depth map</figcaption></figure>
          </div>
          <div class="json">Prediction JSON: {escape(card["prediction"])}</div>
        </div>
"""


def _card_meta_label(record: Mapping[str, Any]) -> str:
    sequence = str(record.get("sequence_id") or "sample")
    return f"{sequence} / {record['video_id']} / frame {int(record['frame_index']):06d} / person {int(record['person_index'])}"


def _format_metrics_summary(metrics: Mapping[str, Any]) -> str:
    rendered: list[str] = []
    for key in sorted(metrics):
        value = metrics[key]
        if isinstance(value, bool):
            continue
        if isinstance(value, int | float):
            rendered.append(f"{key}: {value:.4g}")
    return ", ".join(rendered) if rendered else "N/A"


def _is_string_sequence(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
