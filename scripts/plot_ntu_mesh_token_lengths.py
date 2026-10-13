"""Audit a finished length sweep and export annotated scientific figures/CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motion_understanding.inference.qwen_mesh_length_benchmark import CONDITIONS, summarize
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


def render_memory(result: dict, contract: dict, root: Path):
    """Use recorded allocated peaks; preserve the historical throughput exports."""
    output = root / "figures"
    output.mkdir(exist_ok=True)
    resident = contract["resident_allocated_gib_per_gpu"]
    rows = []
    for point in result["points"]:
        n = point["number_of_frames"]
        for condition in CONDITIONS:
            cases = [c for c in result["cases"]
                     if c["number_of_frames"] == n and c["condition"] == condition]
            summed = max(sum(c["peak_allocated_gib_per_gpu"]) for c in cases)
            if summed != point["conditions"][condition]["max_sum_per_gpu_peak_allocated_gib"]:
                raise ValueError("Memory aggregation differs from the recorded report")
            rows.append({
                "number_of_frames": n, "condition": condition,
                "max_clip_sum_of_per_gpu_peak_allocated_gib": summed,
                "gpu0_max_peak_allocated_gib": max(c["peak_allocated_gib_per_gpu"][0] for c in cases),
                "gpu1_max_peak_allocated_gib": max(c["peak_allocated_gib_per_gpu"][1] for c in cases),
                "resident_gpu0_allocated_gib": resident[0],
                "resident_gpu1_allocated_gib": resident[1],
                "sum_peaks_above_resident_gib": summed - sum(resident),
            })
    with (output / "peak_memory.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
    })
    n = np.array([p["number_of_frames"] for p in result["points"]])
    colors = {"full": "#335c81", "mesh_only_tokens": "#d65a31"}
    labels = {"full": "Full input", "mesh_only_tokens": "Token drop"}

    def panel(ax, key, baseline, title, label_size=10):
        maximum = 0
        for condition in CONDITIONS:
            y = np.array([r[key] for r in rows if r["condition"] == condition])
            maximum = max(maximum, y.max())
            ax.plot(n, y, "o-", color=colors[condition], lw=2.2, ms=6, label=labels[condition])
            for x, value in zip(n, y, strict=True):
                ax.annotate(f"{value:.2f}", (x, value),
                            xytext=(0, 10 if condition == "full" else -16),
                            textcoords="offset points", ha="center",
                            fontsize=label_size, color=colors[condition])
        ax.axhline(baseline, color="#999999", ls="--", lw=1.2,
                   label=f"Resident model: {baseline:.2f} GiB")
        ax.set_xscale("log", base=2)
        ax.set_xticks(n, [str(v) for v in n])
        ax.set_xlim(n.min()/1.2, n.max()*1.2)
        ax.set_ylim(0, maximum*1.22)
        ax.set_xlabel("Number of input frames (log scale)")
        ax.set_ylabel("Peak allocated memory (GiB)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, loc="upper left", fontsize=9)

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    panel(ax, "max_clip_sum_of_per_gpu_peak_allocated_gib", sum(resident),
          "Qwen3.5-9B: sum of per-GPU allocated peaks")
    fig.subplots_adjust(top=0.87, bottom=0.21, left=0.12, right=0.97)
    fig.text(0.5, 0.93, "HF BF16 / SDPA · 2 × RTX 4090 D · batch 1 · fixed 64 output tokens",
             ha="center", fontsize=10, color="#555555")
    fig.text(0.5, 0.025,
             "Includes model weights · maximum across five clips of summed independent per-GPU peaks\n"
             "Each GPU peak is the maximum over five measured repeats; sums are not simultaneous totals.\n"
             "24–96 input frames repeat the original 12 frames in order; allocated memory, not reserved.",
             ha="center", fontsize=9, color="#555555", linespacing=1.7)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output / f"peak_memory_vs_frames.{suffix}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8))
    panel(axes[0], "max_clip_sum_of_per_gpu_peak_allocated_gib", sum(resident), "(a) Sum of per-GPU peaks", 9)
    panel(axes[1], "gpu0_max_peak_allocated_gib", resident[0], "(b) GPU 0", 9)
    panel(axes[2], "gpu1_max_peak_allocated_gib", resident[1], "(c) GPU 1", 9)
    fig.subplots_adjust(top=0.80, bottom=0.22, left=0.055, right=0.98, wspace=0.28)
    fig.suptitle("Qwen3.5-9B: peak allocated GPU memory across input lengths", fontsize=16, y=0.97)
    fig.text(0.5, 0.885, "HF BF16 / SDPA · 2 × RTX 4090 D · batch 1 · fixed 64 output tokens",
             ha="center", color="#555555")
    fig.text(0.5, 0.025,
             "Includes model weights · five clips × five measured repeats; each GPU peak is the maximum over repeats\n"
             "(a) Maximum across clips of the sum of independent GPU peaks; (b/c) each GPU's maximum across clips.\n"
             "Summed peaks are not simultaneous total memory. 24–96 inputs repeat original frames in order.",
             ha="center", fontsize=9, color="#555555", linespacing=1.7)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output / f"peak_memory_per_gpu.{suffix}", dpi=180)
    plt.close(fig)
    snapshot = root / "source_snapshot" / "plot_ntu_mesh_token_lengths_memory.py"
    shutil.copy2(Path(__file__), snapshot)
    atomic_json(output / "peak_memory_validation.json", {
        "complete_matched_coverage": True, "historical_source_frame_hashes_exact": True,
        "native_and_timed_all_keep_parity": True, "summary_recomputed_exactly": True,
        "memory_aggregation_matches_recorded_summary": True,
        "memory_scope": "allocated including weights; separate GPU maxima, not simultaneous totals",
        "measurements_sha256": file_hash(root / "measurements.jsonl"),
        "contract_sha256": file_hash(root / "contract.json"),
        "plot_code_sha256": file_hash(Path(__file__)), "plot_snapshot": str(snapshot),
    })
    print(json.dumps(rows, indent=2))


def render(root: Path, *, memory_only=False):
    status = json.loads((root / "status.json").read_text())
    if status["state"] != "complete":
        raise ValueError("Cannot plot an incomplete sweep")
    contract = json.loads((root / "contract.json").read_text())
    records = [json.loads(line) for line in (root / "measurements.jsonl").read_text().splitlines()]
    result = summarize(records, contract)
    saved = json.loads((root / "summary.json").read_text())
    if result["points"] != saved["points"] or result["cases"] != saved["cases"]:
        raise ValueError("Recomputed results differ from the saved summary")
    for clip in contract["sequence_ids"]:
        for condition in CONDITIONS:
            cases = {c["number_of_frames"]: c for c in result["cases"]
                     if c["sequence_id"] == clip and c["condition"] == condition}
            if 12 in cases:
                for n, case in cases.items():
                    if n > 12 and n % 12 == 0 and case["visual_tokens"] != cases[12]["visual_tokens"] * (n//12):
                        raise ValueError("Repeated frames changed the foreground/full token fraction")
    for workloads in contract["workloads"].values():
        for workload in workloads.values():
            for path, expected in zip(workload["ordered_frame_files"], workload["ordered_frame_sha256"], strict=True):
                if file_hash(Path(path)) != expected:
                    raise ValueError(f"Source frame hash changed: {path}")
    first = contract["workloads"][contract["sequence_ids"][0]][str(contract["frame_counts"][0])]["ordered_frame_files"][0]
    source_root = next(p.parent for p in Path(first).parents if p.name == "source_artifacts")
    if (file_hash(source_root / "source_contract.json") != contract["source_contract_sha256"]
            or file_hash(source_root / "paired_direct_v2/contract.json") != contract["quality_contract_sha256"]):
        raise ValueError("Historical source/quality contract changed")
    previous = [json.loads(line) for line in (source_root / "paired_direct_v2/predictions.jsonl").read_text().splitlines()]
    for clip, workloads in contract["workloads"].items():
        reference = next(r["frame_hashes"] for r in previous if r["sequence_id"] == clip and r["condition"] == "full")
        for workload in workloads.values():
            for path, expected in zip(workload["ordered_frame_files"], workload["ordered_frame_sha256"], strict=True):
                if reference.get(path) != expected:
                    raise ValueError("Input frames differ from the previous five-clip experiment")
    parity = json.loads((root / "parity.json").read_text())
    if {p["number_of_frames"] for p in parity} != {min(contract["frame_counts"]), 12, max(contract["frame_counts"])} & set(contract["frame_counts"]):
        raise ValueError("Missing boundary/baseline native parity receipts")
    if not all(p["native_vision_exact"] and p["prefill_argmax_exact"] and p["native_fixed_64_generation_exact"] for p in parity):
        raise ValueError("Native parity was not verified")
    for p in parity:
        timed = [r for r in records if r["sequence_id"] == contract["sequence_ids"][0]
                 and r["condition"] == "full" and r["number_of_frames"] == p["number_of_frames"]]
        if any(r["generated_ids"] != p["generated_ids"] for r in timed):
            raise ValueError("Timed all-keep generation differs from native parity")
    output = root / "figures"
    output.mkdir(exist_ok=True)
    if memory_only:
        render_memory(result, contract, root)
        return
    points = result["points"]
    rows = []
    for p in points:
        for condition in CONDITIONS:
            c = p["conditions"][condition]
            rows.append({
                "number_of_frames": p["number_of_frames"], "condition": condition,
                "model_videos_per_second": c["model_videos_per_second"],
                "model_frames_per_second": c["model_frames_per_second"],
                "including_processor_videos_per_second": c["including_processor_videos_per_second"],
                "including_processor_frames_per_second": c["including_processor_frames_per_second"],
                "model_seconds": c["mean_clip_median_seconds"]["model_total"],
                "prefill_completion_seconds": c["mean_clip_median_seconds"]["model_prefill_completion"],
                "decode_seconds": c["mean_clip_median_seconds"]["decode"],
                "mean_visual_tokens": c["mean_visual_tokens"],
                "mean_prefix_tokens": c["mean_prefix_tokens"],
                "max_sum_per_gpu_peak_allocated_gib": c["max_sum_per_gpu_peak_allocated_gib"],
                "model_speedup_drop_over_full": p["model_speedup"],
                "including_processor_speedup_drop_over_full": p["including_processor_speedup"],
            })
    with (output / "throughput.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "none",
    })
    n = np.array([p["number_of_frames"] for p in points])
    colors = {"full": "#335c81", "mesh_only_tokens": "#d65a31"}
    labels = {"full": "Full input", "mesh_only_tokens": "Token drop"}

    def axis_style(ax):
        ax.set_xscale("log", base=2)
        ax.set_xticks(n, [str(v) for v in n])
        ax.set_xlim(n.min()/1.2, n.max()*1.2)
        ax.set_xlabel("Number of input frames (log scale)")
        ax.grid(axis="y", alpha=0.2)

    def throughput_panel(ax, metric, title, unit, digits):
        maximum = 0
        for condition in CONDITIONS:
            y = np.array([p["conditions"][condition][metric] for p in points])
            maximum = max(maximum, y.max())
            ax.plot(n, y, "o-", color=colors[condition], lw=2.2, ms=6, label=labels[condition])
            for x, value in zip(n, y, strict=True):
                offset = (0, 9) if condition == "mesh_only_tokens" else (0, -14)
                align = "center"
                if condition == "full" and metric == "model_frames_per_second" and value < 5:
                    offset, align = (12, -3), "left"
                ax.annotate(f"{value:.{digits}f}", (x, value), xytext=offset,
                            textcoords="offset points", ha=align, fontsize=10,
                            color=colors[condition])
        axis_style(ax)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel(unit)
        ax.set_ylim(0, maximum * 1.22)
        ax.legend(frameon=False, loc="best")

    fig = plt.figure(figsize=(12, 8.7))
    layout = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=0.42, wspace=0.23)
    a, b, c = fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1]), fig.add_subplot(layout[1, :])
    throughput_panel(a, "model_videos_per_second", "(a) Request throughput", "Videos / second", 3)
    throughput_panel(b, "model_frames_per_second", "(b) Input-frame throughput", "Frames / second", 1)
    ratio = np.array([p["model_speedup"] for p in points])
    intervals = np.array([p["descriptive_paired_workload_speedup_95_interval"] for p in points])
    c.fill_between(n, intervals[:, 0], intervals[:, 1], color="#d65a31", alpha=0.13,
                   label="95% descriptive paired workload bootstrap")
    c.plot(n, ratio, "o-", color="#d65a31", lw=2.2, ms=6, label="Model throughput speedup")
    c.plot(n, [p["including_processor_speedup"] for p in points], "s--", color="#777777",
           lw=1.6, ms=5, label="Including processor + H2D")
    for x, value in zip(n, ratio, strict=True):
        c.annotate(f"{value:.2f}×", (x, value), xytext=(0, 11), textcoords="offset points", ha="center", color="#d65a31")
    c.axhline(1, color="#bbbbbb", lw=1)
    axis_style(c)
    c.set_ylabel("Token drop / full throughput")
    c.set_ylim(bottom=0.95, top=max(intervals[:, 1].max(), ratio.max())*1.16)
    c.set_title("(c) Relative throughput benefit", loc="left", fontsize=12, fontweight="bold")
    c.legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("Qwen3.5-9B: mesh token dropping across input lengths", fontsize=16, y=0.98)
    fig.text(0.5, 0.933, "HF BF16 / SDPA · 2 × RTX 4090 D · batch 1 · fixed 64 output tokens", ha="center", color="#555555")
    fig.subplots_adjust(top=0.87, bottom=0.18)
    fig.text(0.5, 0.028,
             "Five NTU mesh clips · 2 warmups + 5 repeats per case · mean of clip median latencies\n"
             "24–96 frames repeat the original 12 frames in order: controlled input-length test, not longer natural videos.\n"
             "Model time includes selection, vision, packing, prefill and decode; excludes image preprocessing/H2D.",
             ha="center", fontsize=9, color="#555555", linespacing=1.6)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output / f"throughput_vs_frames.{suffix}", dpi=180)
    plt.close(fig)
    # A compact version of the requested two throughput curves, for slides.
    fig, ax = plt.subplots(figsize=(8, 5.5))
    throughput_panel(ax, "model_frames_per_second", "Qwen3.5-9B: full input vs token drop", "Throughput (frames / second)", 1)
    fig.subplots_adjust(bottom=0.2, top=0.9, left=0.12, right=0.97)
    fig.text(0.5, 0.025, "2 × RTX 4090 D · batch 1 · 64 fixed output tokens · five clips, five repeats\n"
             "24–96 inputs repeat original frames in order; model time excludes processor/H2D.",
             ha="center", fontsize=9, color="#555555", linespacing=1.7)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output / f"frame_throughput.{suffix}", dpi=180)
    plt.close(fig)
    atomic_json(output / "validation.json", {
        "complete_matched_coverage": True, "source_frame_hashes_reverified": True,
        "native_parity_receipts": True, "summary_recomputed_exactly": True,
        "timed_all_keep_ids_match_native": True,
        "repeated_frame_token_fraction_conserved": True,
        "historical_five_clip_frame_hashes_exact": True,
        "measurements_sha256": file_hash(root / "measurements.jsonl"),
        "contract_sha256": file_hash(root / "contract.json"),
        "plot_code_sha256": file_hash(Path(__file__)),
    })
    print(json.dumps([{
        "frames": p["number_of_frames"], "speedup": p["model_speedup"],
        "full_frames_s": p["conditions"]["full"]["model_frames_per_second"],
        "drop_frames_s": p["conditions"]["mesh_only_tokens"]["model_frames_per_second"],
    } for p in points], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--memory-only", action="store_true", help="Export recorded memory curves and CSV")
    args = parser.parse_args()
    render(args.root, memory_only=args.memory_only)


if __name__ == "__main__":
    main()
