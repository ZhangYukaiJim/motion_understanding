from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "render_caption_demo.py"
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))
SPEC = importlib.util.spec_from_file_location("render_caption_demo_module", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
render_caption_demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(render_caption_demo)


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=color).save(path)


def _write_depth(path: Path, *, value: float = 2.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        depth=np.full((8, 8), value, dtype=np.float32),
        mask=np.ones((8, 8), dtype=np.float32),
    )


def _write_caption_jsonl(tmp_path: Path, *, count: int = 2) -> tuple[Path, list[dict[str, object]]]:
    records: list[dict[str, object]] = []
    for index in range(count):
        sample_dir = tmp_path / "samples" / f"sample_{index}"
        frame_path = sample_dir / "frame.jpg"
        background_path = sample_dir / "background.jpg"
        depth_path = sample_dir / "depth.npz"
        _write_rgb(frame_path, (20 + index, 40, 60))
        _write_rgb(background_path, (80, 100 + index, 120))
        _write_depth(depth_path, value=1.0 + index)
        records.append(
            {
                "sample_id": f"seq_a/video_{index}/000001/person_0",
                "sequence_id": "seq_a",
                "video_id": f"video_{index}",
                "frame_index": 1,
                "person_index": 0,
                "prompt": "Describe the action.",
                "mode": "student_swap",
                "response": f"generated caption {index}",
                "references": [f"reference caption {index}"],
                "metrics": {"rouge_l": 0.5 + index, "bleu": 0.25},
                "metadata": {
                    "frame_path": str(frame_path),
                    "background_path": str(background_path),
                    "depth_path": str(depth_path),
                    "pose_path": str(sample_dir / "mhr_pose.npz"),
                },
            }
        )
    caption_jsonl = tmp_path / "captions.jsonl"
    caption_jsonl.write_text(
        "".join(json.dumps(record, ensure_ascii=True) + "\n" for record in records),
        encoding="utf-8",
    )
    return caption_jsonl, records


def test_render_caption_demo_writes_html_assets_and_predictions(tmp_path: Path):
    caption_jsonl, records = _write_caption_jsonl(tmp_path, count=2)
    metrics_json = tmp_path / "metrics.json"
    metrics_json.write_text(json.dumps({"num_samples": 2, "rouge_l": 0.75}), encoding="utf-8")
    output_dir = tmp_path / "demo"

    result = render_caption_demo.render_caption_demo(
        caption_jsonl=caption_jsonl,
        metrics_json=metrics_json,
        checkpoint="/tmp/checkpoints/last.ckpt",
        output_dir=output_dir,
        title="Unit caption samples",
    )

    assert result["num_samples"] == 2
    index_html = output_dir / "index.html"
    assert index_html.exists()
    html = index_html.read_text(encoding="utf-8")
    assert "Unit caption samples" in html
    assert str(caption_jsonl.resolve()) in html
    assert str(metrics_json.resolve()) in html
    assert "/tmp/checkpoints/last.ckpt" in html
    assert "generated caption 0" in html
    assert "reference caption 1" in html

    linked_paths = set(re.findall(r'(?:src="|Prediction JSON: )([^"]+?)(?:">|</div>)', html))
    assert linked_paths
    for relative_path in linked_paths:
        assert (output_dir / relative_path).exists(), relative_path

    first_stem = "seq_a__video_0__000001__person_0"
    assert (output_dir / "assets" / f"{first_stem}_original.jpg").exists()
    assert (output_dir / "assets" / f"{first_stem}_background.jpg").exists()
    depth_png = output_dir / "assets" / f"{first_stem}_depth.png"
    assert depth_png.exists()
    with Image.open(depth_png) as depth_image:
        assert depth_image.mode == "L"
        assert depth_image.size == (8, 8)

    prediction = json.loads((output_dir / "predictions" / f"{first_stem}.json").read_text(encoding="utf-8"))
    assert prediction["caption"] == records[0]["response"]
    assert prediction["response"] == records[0]["response"]
    assert prediction["references"] == records[0]["references"]
    assert prediction["metrics"] == records[0]["metrics"]
    assert prediction["metadata"]["frame_path"] == str(Path(records[0]["metadata"]["frame_path"]).resolve())
    assert prediction["checkpoint"] == "/tmp/checkpoints/last.ckpt"
    assert prediction["source_jsonl"] == str(caption_jsonl.resolve())


def test_render_caption_demo_respects_max_samples(tmp_path: Path):
    caption_jsonl, _records = _write_caption_jsonl(tmp_path, count=3)
    output_dir = tmp_path / "demo"

    render_caption_demo.render_caption_demo(caption_jsonl=caption_jsonl, output_dir=output_dir, max_samples=1)

    predictions = sorted((output_dir / "predictions").glob("*.json"))
    assert len(predictions) == 1
    html = (output_dir / "index.html").read_text(encoding="utf-8")
    assert "generated caption 0" in html
    assert "generated caption 1" not in html


def test_render_caption_demo_rejects_existing_non_empty_output_without_overwrite(tmp_path: Path):
    caption_jsonl, _records = _write_caption_jsonl(tmp_path, count=1)
    output_dir = tmp_path / "demo"
    output_dir.mkdir()
    (output_dir / "stale.txt").write_text("stale", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--overwrite"):
        render_caption_demo.render_caption_demo(caption_jsonl=caption_jsonl, output_dir=output_dir)

    render_caption_demo.render_caption_demo(caption_jsonl=caption_jsonl, output_dir=output_dir, overwrite=True)
    assert not (output_dir / "stale.txt").exists()
    assert (output_dir / "index.html").exists()


def test_render_caption_demo_missing_required_metadata_path_fails_clearly(tmp_path: Path):
    caption_jsonl, records = _write_caption_jsonl(tmp_path, count=1)
    bad_record = dict(records[0])
    bad_metadata = dict(bad_record["metadata"])
    bad_metadata.pop("depth_path")
    bad_record["metadata"] = bad_metadata
    caption_jsonl.write_text(json.dumps(bad_record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="metadata is missing required paths.*depth_path"):
        render_caption_demo.render_caption_demo(caption_jsonl=caption_jsonl, output_dir=tmp_path / "demo")


def test_render_caption_demo_missing_source_file_fails_clearly(tmp_path: Path):
    caption_jsonl, records = _write_caption_jsonl(tmp_path, count=1)
    missing_frame = Path(records[0]["metadata"]["frame_path"])
    missing_frame.unlink()

    with pytest.raises(FileNotFoundError, match="metadata.frame_path"):
        render_caption_demo.render_caption_demo(caption_jsonl=caption_jsonl, output_dir=tmp_path / "demo")
