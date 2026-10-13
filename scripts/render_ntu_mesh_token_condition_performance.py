"""Scientific figures and table for the completed four-condition performance run."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motion_understanding.inference.qwen_mesh_token_conditions import CONDITIONS
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from summarize_ntu_mesh_token_conditions import COLORS, LABELS


def render(directory):
    if json.loads((directory / "status.json").read_text())["state"] != "complete":
        raise ValueError("Performance run is incomplete")
    summary = json.loads((directory / "summary.json").read_text())
    fixed = summary["modes"]["fixed_64"]["conditions"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key, divisor, label in zip(
        axes,
        (
            "mean_flops",
            "model_videos_per_second",
            "mean_sum_per_gpu_peak_allocated_gib",
        ),
        (1e12, 1, 1),
        (
            "Arithmetic FLOPs / TFLOPs",
            "Model throughput / videos/s",
            "Sum of per-GPU allocated peaks / GiB",
        ),
    ):
        values = [fixed[c][key] / divisor for c in CONDITIONS]
        bars = ax.bar(np.arange(4), values, color=COLORS)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_xticks(np.arange(4), LABELS, rotation=25, ha="right")
        ax.set_ylim(0, max(values) * 1.17)
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Qwen3.5-9B BF16 · 5 matched NTU clips · batch one · 64 fixed outputs · 2 RTX 4090 D GPUs"
    )
    fig.savefig(directory / "performance.png", dpi=180)
    fig.savefig(directory / "performance.svg")
    plt.close(fig)
    tables = []
    for mode in ("fixed_64", "direct_eos"):
        rows = ""
        for condition, label in zip(CONDITIONS, LABELS):
            r = summary["modes"][mode]["conditions"][condition]
            rows += f"<tr><td>{label}</td><td>{r['mean_flops'] / 1e12:.3f}</td><td>{r['model_videos_per_second']:.3f}</td><td>{r['decoded_images_to_output_videos_per_second']:.3f}</td><td>{r['mean_clip_median_seconds']['model_prefill_completion'] * 1000:.1f}</td><td>{r['mean_sum_per_gpu_peak_allocated_gib']:.3f}</td><td>{r['mean_additional_above_resident_gib']:.3f}</td></tr>"
        tables.append(
            f'<h2>{mode}</h2><div class="scroll"><table><tr><th>Condition</th><th>TFLOPs</th><th>model videos/s</th><th>incl. crop/processor videos/s</th><th>prefill ms</th><th>Peak GiB</th><th>Above weights GiB</th></tr>{rows}</table></div>'
        )
    contract = json.loads((directory / "contract.json").read_text())
    input_illustration = (
        '<img src="input_conditions.png" alt="四条件输入示意">'
        if (directory / "input_conditions.png").exists()
        else ""
    )
    document = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Four-condition matched performance</title><style>body{{font:16px/1.65 system-ui;color:#223044;max-width:1200px;margin:32px auto;padding:0 16px;background:#f6f8fb}}img{{width:100%}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #dfe4ec}}.scroll{{overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style><h1>Full / Token drop / Background merge / Cropped input</h1><p>相同五条 NTU 视频，HF Qwen3.5-9B BF16，两个 RTX 4090 D，batch one，2 warmups / 5 repeats。所有四条件本次重新测量；不是拼接不同轮次的时延。</p><img src="performance.png" alt="FLOPs、吞吐和显存比较">{"".join(tables)}<p>固定 64 outputs = prefill + 63 cached forwards，用于公平比较。direct_eos 使用原 Direct prompt 和 192-token 上限，遇 EOS 停止；输出长度不同。以上只度量这五条视频，完整 3,291 条视频的准确率单独报告。</p><p>FLOPs 是独立非计时 pass 的算术估计；显存是含权重的独立 GPU allocated peaks 之和，不是 reserved 显存或同时总峰值。model time 含 selection、patch embed、vision、packing、prefill、decode；含预处理的吞吐还计入逐帧 tight crop、processor 和 H2D，从已解码 PIL 图开始，不含磁盘/mesh 提取。</p><p>Merge 在 vision 第一层前逐帧将纯背景原生 2×2 groups 合并为一个 group，并使用 ToMe 的 log(size) vision attention；原生 merger 最终产生每帧一个背景 LM token。Crop 是每帧包括所有人的紧矩形，独立 native resizing。</p>{input_illustration}<p><a href="summary.json">完整汇总</a> · <a href="measurements.jsonl">全部请求</a> · <a href="performance.svg">SVG</a> · <a href="validation.json">数据校验</a></p><details><summary>Experiment contract</summary><pre>{html.escape(json.dumps(contract, indent=2, ensure_ascii=False))}</pre></details></html>"""
    (directory / "report.html").write_text(document)
    atomic_json(
        directory / "report_provenance.json",
        {
            "report_source_sha256": file_hash(Path(__file__)),
            "summary_sha256": file_hash(directory / "summary.json"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    render(parser.parse_args().directory)


if __name__ == "__main__":
    main()
