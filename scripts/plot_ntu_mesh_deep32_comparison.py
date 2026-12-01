"""Render the audited Full / Deep32 / ToMe r=4 / Crop four-panel comparison."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from benchmark_ntu_mesh_deep32_comparison import CONDITIONS, DEEP, TOME, read, summarize
from motion_understanding.inference.ntu_mesh_tome_evaluation import audit_performance
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


NAMES = ["Full", "Deep32\n(ours)", "ToMe r=4", "Crop"]
COLORS = ["#337AB0", "#E39548", "#7855AF", "#299C88"]


def render(performance, output):
    status = read(performance / "status.json")
    validation = read(performance / "validation.json")
    if status["state"] != "complete" or validation["state"] != "complete":
        raise ValueError("Fresh performance run must finish and pass its final audit")
    measurements = performance / "measurements.jsonl"
    if file_hash(measurements) != validation["measurements_sha256"]:
        raise ValueError("Raw performance measurements changed after validation")
    records = [json.loads(line) for line in measurements.read_text().splitlines()]
    contract = read(performance / "contract.json")
    clips = list(dict.fromkeys(row["sequence_id"] for row in records))
    audit_performance(
        records,
        clips,
        CONDITIONS,
        contract["warmups"],
        contract["repeats"],
        ("fixed_64",),
    )
    if len(clips) != 5 or status["clips"] != 5:
        raise ValueError("Require the complete original five-clip performance workload")
    saved = read(performance / "summary.json")
    reproduced = summarize(
        records,
        saved["model_resident_gib_per_gpu"],
        conditions=CONDITIONS,
        modes=("fixed_64",),
    )
    if saved != reproduced:
        raise ValueError("Performance summary differs from raw measurements")
    summary = saved["modes"]["fixed_64"]["conditions"]
    accuracy, provenance = {}, {}
    for root in (TOME, DEEP):
        if read(root / "report/validation.json")["state"] != "complete":
            raise ValueError("Historical full-test accuracy audit incomplete")
        saved_accuracy = read(root / "report/summary.json")
        audited_accuracy = saved_accuracy.get("full_test", saved_accuracy)
        if audited_accuracy["clips"] != 3291:
            raise ValueError("Accuracy must cover all 3291 original clips")
        source = root / "report/comparison.csv"
        with source.open() as handle:
            for row in csv.DictReader(handle):
                key = (
                    "accuracy_percent"
                    if "accuracy_percent" in row
                    else "json_accuracy_percent"
                )
                audited = audited_accuracy["conditions"][row["condition"]]
                if audited["total"] != 3291 or not math.isclose(
                    float(row[key]), 100 * audited["accuracy"], abs_tol=1e-10
                ):
                    raise ValueError(
                        "Accuracy CSV differs from audited full-test counts"
                    )
                accuracy[row["condition"]] = {
                    "accuracy_percent": float(row[key]),
                    "exact_label_accuracy_percent": float(
                        row["exact_label_accuracy_percent"]
                    ),
                    "mean_visual_tokens": float(row["mean_visual_tokens"]),
                    "accuracy_source": str(source),
                }
        provenance[str(source)] = file_hash(source)
        for name in ("validation.json", "summary.json"):
            path = root / "report" / name
            provenance[str(path)] = file_hash(path)
    rows = []
    for condition, name in zip(CONDITIONS, NAMES):
        cost = summary[condition]
        rows.append(
            {
                "condition": condition,
                "display_name": name.replace("\n", " "),
                **accuracy[condition],
                "tflops": cost["mean_flops"] / 1e12,
                "model_videos_per_second": cost["model_videos_per_second"],
                "inclusive_videos_per_second": cost[
                    "decoded_images_to_output_videos_per_second"
                ],
                "summed_gpu_peak_allocated_gib": cost[
                    "mean_sum_per_gpu_peak_allocated_gib"
                ],
                "performance_source": str(performance / "summary.json"),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.5))
    specs = [
        ("accuracy_percent", "NTU JSON accuracy (%)", (0, 82)),
        ("tflops", "Arithmetic cost (TFLOPs)", None),
        ("model_videos_per_second", "Model throughput (videos/s)", None),
        ("summed_gpu_peak_allocated_gib", "Sum of GPU allocated peaks (GiB)", None),
    ]
    for ax, (key, title, limits) in zip(axes, specs):
        values = [row[key] for row in rows]
        ax.bar(range(4), values, color=COLORS, width=0.7, zorder=3)
        ax.set_title(title, fontsize=14, pad=12)
        ax.set_xticks(range(4), NAMES, fontsize=12)
        ax.get_xticklabels()[1].set_fontweight("bold")
        ax.set_ylim(*(limits or (0, max(values) * 1.17)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.grid(axis="y", color="#E8E8E8", linewidth=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8A8A8A")
        ax.tick_params(axis="x", length=0, pad=9)
        for index, value in enumerate(values):
            ax.annotate(
                f"{value:.2f}",
                (index, value),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold" if index == 1 else "normal",
            )
    fig.suptitle(
        "Qwen3.5-9B BF16 · accuracy: 3,291 NTU clips · cost: 5 clips, 12 frames, fixed 64 outputs",
        fontsize=17,
        y=0.98,
    )
    footnote = (
        "Cost: fresh measurements for all four conditions on 2 × RTX 4090 D; two warmups and five timed repeats per clip/condition.\n"
        "Throughput excludes CPU crop/processor/H2D. FLOPs are arithmetic estimates. Memory sums independent per-GPU allocated peaks, including weights."
    )
    fig.text(
        0.5,
        0.025,
        footnote,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#505050",
        linespacing=1.5,
    )
    fig.subplots_adjust(left=0.042, right=0.99, bottom=0.23, top=0.84, wspace=0.27)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(output / f"comparison.{extension}", dpi=220, facecolor="white")
    plt.close(fig)
    provenance.update(
        {
            str(performance / name): file_hash(performance / name)
            for name in (
                "summary.json",
                "contract.json",
                "validation.json",
                "measurements.jsonl",
            )
        }
    )
    atomic_json(
        output / "plot_data.json",
        {
            "conditions": rows,
            "source_sha256": provenance,
            "accuracy_clips": 3291,
            "performance_clips": clips,
            "performance_contract": contract,
        },
    )
    table = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(value))}</td>"
            for value in (
                row["display_name"],
                f"{row['accuracy_percent']:.2f}",
                f"{row['tflops']:.2f}",
                f"{row['model_videos_per_second']:.3f}",
                f"{row['summed_gpu_peak_allocated_gib']:.2f}",
            )
        )
        + "</tr>"
        for row in rows
    )
    (output / "report.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Full, Deep32, ToMe and Crop</title>"
        "<style>body{font:16px system-ui;max-width:1600px;margin:30px auto;padding:0 20px}img{width:100%}td,th{padding:10px 20px;text-align:right}table{border-collapse:collapse}tr{border-bottom:1px solid #ddd}</style>"
        "<h1>Qwen3.5-9B: Full, Deep32 (ours), ToMe r=4, Crop</h1>"
        "<p>Accuracy reuses audited results on all 3,291 NTU clips. All four cost conditions were freshly measured together on the same five clips, 12 frames each, with fixed 64-token outputs.</p>"
        "<img src='comparison.png' alt='Four-condition accuracy, FLOPs, throughput and allocated memory'>"
        "<table><tr><th>Condition</th><th>JSON accuracy (%)</th><th>TFLOPs</th><th>Videos/s</th><th>Summed peaks (GiB)</th></tr>"
        + table
        + "</table><p>"
        + html.escape(footnote).replace("\n", "<br>")
        + "</p>"
        "<p>Accuracy primary JSON and secondary exact-label metrics remain separate; the chart uses primary JSON accuracy. No new full-test accuracy inference. Driver: 580.178.04 for all fresh costs; historical accuracy spans sessions.</p>"
        "<p><a href='comparison.svg'>SVG</a> · <a href='comparison.pdf'>PDF</a> · <a href='comparison.csv'>CSV</a> · <a href='plot_data.json'>Data and provenance</a></p>"
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--performance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.performance, args.output)
