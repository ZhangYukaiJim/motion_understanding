"""Build a compact interactive comparison from measured first-layer maps."""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


def build(report_dir: Path, frames_dir: Path, output: Path, clip: str, caption: str):
    from motion_understanding.utils.mesh_experiment import file_hash

    receipt = json.loads((report_dir / "attention_report.json").read_text())
    if file_hash(report_dir / "attention_maps.npz") != receipt["maps_sha256"]:
        raise ValueError("Attention map checksum mismatch")
    expected = {Path(name).name: digest for name, digest in receipt["frames_sha256"].items()}
    actual = {path.name: file_hash(path) for path in frames_dir.glob("*.png")}
    if actual != expected:
        raise ValueError("Viewer frames differ from model inputs")
    with np.load(report_dir / "attention_maps.npz", allow_pickle=False) as stored:
        data = {"frames": receipt["frames"], "fps": receipt["fps"], "clip": clip,
                "caption": caption, "models": {}, "images": []}
        for name in ("gemma3", "qwen35"):
            metadata = receipt["metadata"][name]
            values = stored[name][::metadata["temporal_patch_size"]]
            masks = stored[name+"_silhouette"][::metadata["temporal_patch_size"]]
            cells = values.shape[-2] * values.shape[-1]
            rows = []
            for maps, mask in zip(values, masks, strict=True):
                modes = []
                for heads in maps:
                    metrics = []
                    for head in heads:
                        flat = head.flatten()
                        metrics.append({"mesh": round(float((head*mask).sum()), 6),
                            "area": round(float(mask.mean()), 6),
                            "top20": round(float(np.sort(flat)[-int(np.ceil(.2*cells)):].sum()), 6)})
                    modes.append(metrics)
                rows.append(modes)
            density = values * cells
            if name == "gemma3":
                # Average density (equivalently sum probability) over 2x2 patches.
                t, q, heads, h, w = density.shape
                density = density.reshape(t, q, heads, h//2, 2, w//2, 2).mean(axis=(4, 6))
            encoded = np.round((np.clip(np.log2(np.maximum(density, 2.**-20)), -20, 12)+20)/32*255).astype('uint8')
            data["models"][name] = {"label": metadata["label"], "grid": metadata["grid"],
                "display": list(density.shape[-2:]), "input": metadata["input_size"],
                "temporal": metadata["temporal_patch_size"], "metrics": rows,
                "encoded": base64.b64encode(encoded.tobytes()).decode()}
        for path in sorted(frames_dir.glob("*.png")):
            image = Image.open(path).convert("RGB")
            image.thumbnail((576, 320))
            stream = BytesIO()
            image.save(stream, format="PNG")
            data["images"].append("data:image/png;base64,"+base64.b64encode(stream.getvalue()).decode())
    if len(data["images"]) != data["frames"]:
        raise ValueError("Frame/report count mismatch")
    template = Path(__file__).resolve().parents[1] / "src/motion_understanding/visualization/mesh_attention.html"
    markup = template.read_text().replace("__ATTENTION_DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    if len(markup.encode()) >= 1_000_000:
        raise ValueError("Inline comparison exceeds 1 MB")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markup)
    print(f"Saved comparison ({len(markup.encode()):,} bytes): {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip", default="mesh clip")
    parser.add_argument("--caption", default="First vision layer · pretrained native VLM weights")
    args = parser.parse_args()
    build(args.report_dir, args.frames_dir, args.output, args.clip, args.caption)


if __name__ == "__main__":
    main()
