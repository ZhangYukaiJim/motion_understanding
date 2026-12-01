"""Plot four measured throughput curves, with the legend sorted by endpoints."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motion_understanding.inference.qwen_mesh_four_condition_lengths import (
    CONDITIONS,
    summarize,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


NAMES = {
    "full": "Full",
    "deep32": "Deep32 (ours)",
    "tome_r4": "ToMe r=4",
    "cropped_input": "Crop",
}
COLORS = {
    "full": "#337AB0",
    "deep32": "#E39548",
    "tome_r4": "#7855AF",
    "cropped_input": "#299C88",
}


def read(path):
    return json.loads(Path(path).read_text())


def endpoint_order(points):
    """Descending throughput at the largest measured frame count."""
    last = max(points, key=lambda p: p["number_of_frames"])
    return sorted(
        CONDITIONS,
        key=lambda c: last["conditions"][c]["model_frames_per_second"],
        reverse=True,
    )


def render(root):
    if read(root / "status.json")["state"] != "complete":
        raise ValueError("Length sweep has not completed")
    validation = read(root / "validation.json")
    if validation["state"] != "complete":
        raise ValueError("Length sweep has not passed its final audit")
    for name in ("measurements", "contract"):
        if (
            file_hash(
                root / f"{name}.json"
                if name == "contract"
                else root / "measurements.jsonl"
            )
            != validation[f"{name}_sha256"]
        ):
            raise ValueError(f"Audited {name} changed")
    contract = read(root / "contract.json")
    for path, digest in contract["reference_receipts"].items():
        if file_hash(Path(path)) != digest:
            raise ValueError(f"Historical input/reference changed: {path}")
    repo = Path(__file__).resolve().parents[1]
    for path, digest in read(root / "source_receipts.json").items():
        snapshot = root / "source_snapshot" / Path(path).relative_to(repo)
        if file_hash(snapshot) != digest:
            raise ValueError(f"Frozen source snapshot changed: {snapshot}")
    if "imported_run" in contract:
        imported = root / "imported_run.json"
        if file_hash(imported) != contract["imported_run"]["sha256"]:
            raise ValueError("Imported-run provenance changed")
        for path, digest in read(imported)["source_receipts"].items():
            snapshot = root / "imported_source_snapshot" / Path(path).relative_to(repo)
            if file_hash(snapshot) != digest:
                raise ValueError("Imported execution snapshot changed")
    seen = set()
    for workloads in contract["workloads"].values():
        for workload in workloads.values():
            for path, digest in zip(
                workload["ordered_frame_files"],
                workload["ordered_frame_sha256"],
                strict=True,
            ):
                if path not in seen:
                    if file_hash(Path(path)) != digest:
                        raise ValueError(f"Original source frame changed: {path}")
                    seen.add(path)
    records = [
        json.loads(line)
        for line in (root / "measurements.jsonl").read_text().splitlines()
    ]
    summary = summarize(records, contract)
    if summary != read(root / "summary.json"):
        raise ValueError("Saved summary differs from raw measured requests")
    parity = read(root / "parity.json")
    if {p["number_of_frames"] for p in parity} != {4, 12, 96}:
        raise ValueError("Missing boundary and baseline native parity receipts")
    for receipt in parity:
        if not (
            receipt["native_vision_exact"]
            and receipt["native_fixed_64_generation_exact"]
            and receipt["prefill_logits_max_abs_error"] == 0
        ):
            raise ValueError("Native parity gate was not exact")
        for row in records:
            if (row["sequence_id"], row["number_of_frames"], row["condition"]) == (
                contract["sequence_ids"][0],
                receipt["number_of_frames"],
                "full",
            ) and row["generated_ids"] != receipt["generated_ids"]:
                raise ValueError("Timed full IDs differ from native fixed64 outputs")
    output = root / "figures"
    output.mkdir(exist_ok=True)
    rows = []
    for point in summary["points"]:
        for condition in CONDITIONS:
            cost = point["conditions"][condition]
            rows.append(
                {
                    "number_of_frames": point["number_of_frames"],
                    "condition": condition,
                    "display_name": NAMES[condition],
                    **{
                        key: value
                        for key, value in cost.items()
                        if key != "mean_clip_median_seconds"
                    },
                    "model_seconds": cost["mean_clip_median_seconds"]["model_total"],
                }
            )
    with (output / "throughput.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    points = summary["points"]
    order = endpoint_order(points)
    frames = np.array([point["number_of_frames"] for point in points])
    values = {
        condition: np.array(
            [
                point["conditions"][condition]["model_frames_per_second"]
                for point in points
            ]
        )
        for condition in CONDITIONS
    }
    fig, ax = plt.subplots(figsize=(11, 7.8))
    handles = {}
    for condition in order:
        (handles[condition],) = ax.plot(
            frames,
            values[condition],
            "o-",
            color=COLORS[condition],
            lw=2.6,
            ms=6.5,
            label=NAMES[condition],
            zorder=3,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(frames, [str(n) for n in frames])
    ax.set_xlim(frames.min() / 1.21, frames.max() * 1.20)
    maximum = max(v.max() for v in values.values())
    ax.set_ylim(0, maximum * 1.29)
    ax.set_xlabel("Number of input frames (log scale)", labelpad=10)
    ax.set_ylabel("Throughput (frames / second)")
    ax.set_title(
        "Qwen3.5-9B: Full, Deep32, ToMe and Crop",
        loc="left",
        fontsize=18,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", color="#E7E7E7", lw=0.8, zorder=0)
    legend = ax.legend(
        [handles[c] for c in order],
        [NAMES[c] for c in order],
        loc="upper left",
        frameon=False,
        fontsize=13,
        borderaxespad=0.7,
    )
    for text, condition in zip(legend.get_texts(), order):
        if condition == "deep32":
            text.set_fontweight("bold")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.90, bottom=0.22)
    # Place dense low-length labels in vertical order without changing data.
    # Leader lines identify the original point whenever a label must move.
    fig.canvas.draw()
    placements = []
    pixels_per_point = fig.dpi / 72
    for index, n in enumerate(frames):
        ranked = sorted(CONDITIONS, key=lambda c: values[c][index])
        raw = np.array(
            [ax.transData.transform((n, values[c][index]))[1] for c in ranked]
        )
        desired = raw.copy()
        gap = 19 * pixels_per_point
        for j in range(1, len(desired)):
            desired[j] = max(desired[j], desired[j - 1] + gap)
        shift = (desired - raw).mean()
        desired -= shift
        desired += max(0, ax.bbox.y0 + 8 - desired[0])
        for condition, point_y, label_y in zip(ranked, raw, desired):
            dy = (label_y - point_y) / pixels_per_point
            # At the right endpoint, left-aligned labels expose curve order.
            dx, align = (
                (12, "left")
                if index == len(frames) - 1
                else (-12, "right")
                if index == 0
                else (10, "left")
            )
            annotation = ax.annotate(
                f"{values[condition][index]:.1f}",
                (n, values[condition][index]),
                xytext=(dx, dy),
                textcoords="offset points",
                color=COLORS[condition],
                fontsize=11.5,
                ha=align,
                va="center",
                fontweight="bold" if condition == "deep32" else "normal",
                arrowprops={
                    "arrowstyle": "-",
                    "color": COLORS[condition],
                    "lw": 0.7,
                    "alpha": 0.65,
                },
                zorder=5,
            )
            placements.append(annotation)
    footnote = (
        "2 × RTX 4090 D · HF BF16/SDPA · batch 1 · 64 fixed output tokens · five clips, five repeats\n"
        "24–96 inputs repeat original frames in order; model time excludes CPU crop/processor/H2D."
    )
    if "imported_run" in contract:
        footnote += "\nSweep resumed after GPU interruption; only complete matched cases were preserved."
    fig.text(
        0.5,
        0.055,
        footnote,
        ha="center",
        va="bottom",
        fontsize=10.5,
        color="#555555",
        linespacing=1.7,
    )
    for extension in ("png", "svg", "pdf"):
        fig.savefig(
            output / f"throughput_vs_frames.{extension}", dpi=220, facecolor="white"
        )
    plt.close(fig)
    shutil.copyfile(Path(__file__), output / "plot_source.py")
    atomic_json(
        output / "validation.json",
        {
            "state": "complete",
            "summary_recomputed_exactly": True,
            "original_frame_hashes_verified": True,
            "frozen_sources_verified": True,
            "native_and_timed_full_fixed64_parity": True,
            "legend_order": order,
            "legend_sorted_by": "descending model frames/s at 96 frames",
            "measurements_sha256": validation["measurements_sha256"],
            "contract_sha256": validation["contract_sha256"],
            "plot_source_sha256": file_hash(Path(__file__)),
        },
    )
    (output / "report.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Four-condition throughput versus input frames</title>"
        "<style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:0 20px}img{width:100%}</style>"
        "<h1>Qwen3.5-9B: throughput versus input length</h1>"
        "<img src='throughput_vs_frames.png' alt='Full, Deep32, ToMe r=4 and Crop throughput'>"
        "<p>" + html.escape(footnote).replace("\n", "<br>") + "</p>"
        "<p>All four conditions freshly measured in matched clip/length cases, with two warmups and five timed repeats per condition. Throughput is input frames per second; videos/s and preprocessing-inclusive rates are separate CSV columns. Repeated frames do not represent natural long videos or action accuracy.</p>"
        "<p>Legend order, highest throughput at 96 frames first: "
        + ", ".join(html.escape(NAMES[c]) for c in order)
        + ".</p>"
        "<p><a href='throughput_vs_frames.svg'>SVG</a> · <a href='throughput_vs_frames.pdf'>PDF</a> · <a href='throughput.csv'>CSV</a></p>"
    )
    print("Legend order: " + ", ".join(NAMES[c] for c in order))
    for point in points:
        print(
            point["number_of_frames"],
            {
                NAMES[c]: round(point["conditions"][c]["model_frames_per_second"], 3)
                for c in order
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    render(parser.parse_args().root)
