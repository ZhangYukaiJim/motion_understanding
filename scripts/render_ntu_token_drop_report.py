"""Render the completed five-clip paired trial with videos and raw responses."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def render(root: Path, run_name: str):
    output = root / run_name
    summary = json.loads((output / "summary.json").read_text())
    contract = json.loads((output / "contract.json").read_text())
    source = json.loads((root / "source_contract.json").read_text())
    if not summary["complete"] or len(summary["records"]) != 10:
        raise ValueError("Report requires a completed five-pair trial")
    rows = {}
    for row in summary["records"]:
        rows.setdefault(row["sequence_id"], {})[row["condition"]] = row
    cases = []
    for clip in source["clips"]:
        name = clip["sequence_id"]
        full = rows[name]["full"]
        dropped = rows[name]["mesh_only_tokens"]
        image = Image.open(root / "samples" / name / "display/06.png").convert("RGB")
        with np.load(
            output / "token_masks" / f"{name}.npz", allow_pickle=False
        ) as masks:
            t, h, w = masks["grid_thw"][6].tolist()
            groups = h * w // 4
            mask = masks["merged_keep"][6 * groups : 7 * groups].reshape(h // 2, w // 2)
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for y, x in zip(*np.nonzero(mask)):
            left, top = x * image.width / (w // 2), y * image.height / (h // 2)
            right, bottom = (
                (x + 1) * image.width / (w // 2),
                (y + 1) * image.height / (h // 2),
            )
            draw.rectangle(
                (left, top, right - 1, bottom - 1),
                fill=(50, 160, 240, 60),
                outline=(50, 160, 240, 180),
                width=1,
            )
        annotated = Image.alpha_composite(image.convert("RGBA"), overlay)
        annotated.save(output / f"{name}_kept_groups.png")
        before = full["token_counts"]["language_visual_tokens_kept"]
        after = dropped["token_counts"]["language_visual_tokens_kept"]
        blocks = []
        for title, row in [
            ("No token drop", full),
            ("Drop pure background groups", dropped),
        ]:
            status = "Correct" if row["correct"] else "Incorrect"
            blocks.append(
                f"<section><h3>{title}</h3><p><strong>{escape(str(row['parsed_label']))}</strong> · {status}</p>"
                f"<pre>{escape(row['response'])}</pre><p>{row['token_counts']['language_visual_tokens_kept']} visual language tokens · "
                f"{row['generated_tokens']} output tokens · parseable JSON: {row['valid_json']}</p></section>"
            )
        cases.append(
            f"<article><h2>{escape(clip['action'])} <small>{escape(name)}</small></h2>"
            f"<p>Ground truth: {escape(clip['action'])} · visual tokens {before} → {after} "
            f'({100 * (1 - after / before):.2f}% removed)</p><div class="pair">'
            f'<video controls preload="metadata" src="../samples/{name}/mesh_video.webm" aria-label="Original mesh display sequence"></video>'
            f'<figure><img src="{name}_kept_groups.png" alt="Retained merger groups at sampled frame six"><figcaption>Kept 2×2 merger groups · frame 6</figcaption></figure>'
            f'</div><div class="pair">{"".join(blocks)}</div></article>'
        )
    conditions = summary["conditions"]
    a = conditions["full"]
    b = conditions["mesh_only_tokens"]
    content = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NTU mesh token drop · five paired clips</title>
<style>html{{color-scheme:light dark;font-family:system-ui,sans-serif}}body{{max-width:1100px;margin:auto;padding:24px}}h1,h2,h3{{font-weight:600}}small{{font-size:.7em;font-weight:400}}.pair{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px}}video,img{{width:100%;height:auto}}figure{{margin:0}}article{{border-top:1px solid #8886;margin-top:24px;padding-top:12px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}@media(max-width:650px){{.pair{{grid-template-columns:1fr}}body{{padding:16px}}}}details{{margin-top:24px}}p{{line-height:1.5}}</style></head><body>
<h1>NTU mesh token drop · five paired clips</h1>
<p>Qwen3.5-9B BF16 · Direct · twelve chronological images · thinking disabled · greedy decoding.</p>
<p><strong>No drop: {a["correct"]}/5 correct. Mesh groups only: {b["correct"]}/5 correct.</strong>
Visual language tokens: {a["visual_tokens"]} → {b["visual_tokens"]} ({100 * (1 - b["visual_tokens"] / a["visual_tokens"]):.2f}% removed).</p>
<p>Pure background groups are removed before the first vision block. Every merger group containing any mesh pixel survives. Original spatial positions and text prompt tokens remain.
The historical 73.96% result used Ollama Q4_K_M on 3,291 clips. This HF BF16 five-clip diagnostic uses its exact Direct prompt and source frames, with an explicit 200,704-pixel image budget. It is a separate experiment.</p>
{"".join(cases)}
<details><summary>Exact Direct prompt</summary><pre>{escape(contract["prompt"])}</pre></details>
<details><summary>Measured contract and parity checks</summary><pre>{escape(json.dumps(contract, indent=2))}</pre>
<pre>{escape(json.dumps([r["parity"] for r in summary["records"] if r["parity"]], indent=2))}</pre></details>
<p>Videos play the 12 sampled frames at 3fps for inspection. This is not the original NTU capture timeline. Timing includes parity work on the first full condition and is not a speedup benchmark.</p>
</body></html>"""
    (output / "report.html").write_text(content)
    print(output / "report.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-name", default="paired_direct_v1")
    args = parser.parse_args()
    render(args.root, args.run_name)
