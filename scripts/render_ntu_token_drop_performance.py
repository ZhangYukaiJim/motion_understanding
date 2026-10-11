"""Render the saved five-clip performance measurements without GPU work."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(root, run_name):
    output = root / run_name
    summary = json.loads((output / "summary.json").read_text())
    contract = json.loads((output / "contract.json").read_text())
    fixed = summary["modes"]["fixed_64"]
    comparison = fixed["comparison"]
    conditions = ("full", "mesh_only_tokens")
    labels = ("Full tokens", "Mesh tokens")
    values = [fixed["conditions"][condition] for condition in conditions]
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    x = np.arange(2)
    bottom = np.zeros(2)
    for phase, name, color in (
        ("vision", "Vision", "#3478b8"),
        ("prefill", "LM prefill", "#75a9d3"),
        ("decode", "Cached decode", "#bd7b46"),
    ):
        points = np.array([r["mean_flops_by_phase"][phase] / 1e12 for r in values])
        axes[0].bar(x, points, bottom=bottom, label=name, color=color, width=0.55)
        bottom += points
    axes[0].set_title("Arithmetic FLOPs per clip")
    axes[0].set_ylabel("TFLOPs (multiply-add = 2)")
    for i, number in enumerate(bottom):
        axes[0].text(i, number + 0.6, f"{number:.2f}", ha="center")
    bottom = np.zeros(2)
    for phase, name, color in (
        ("preprocess_h2d", "Processor + H2D", "#a8b0b8"),
        ("vision", "Vision", "#3478b8"),
        ("prefill", "LM prefill", "#75a9d3"),
        ("decode", "Cached decode", "#bd7b46"),
    ):
        points = np.array([r["mean_clip_median_seconds"][phase] for r in values])
        axes[1].bar(x, points, bottom=bottom, label=name, color=color, width=0.55)
        bottom += points
    axes[1].set_title("64 output tokens: latency")
    axes[1].set_ylabel("Seconds; mean of per-clip medians")
    axes[1].legend(fontsize=8)
    resident = sum(summary["model_resident_gib_per_gpu"])
    transient = [r["mean_additional_above_resident_gib"] for r in values]
    axes[2].bar(x, [resident] * 2, label="Resident model", color="#a8b0b8", width=0.55)
    axes[2].bar(
        x,
        transient,
        bottom=resident,
        label="Additional peak",
        color="#3478b8",
        width=0.55,
    )
    for i, row in enumerate(values):
        axes[2].text(
            i,
            row["mean_sum_per_gpu_peak_allocated_gib"] + 0.15,
            f"{row['mean_sum_per_gpu_peak_allocated_gib']:.2f}",
            ha="center",
        )
    axes[2].set_title("Peak allocated memory")
    axes[2].set_ylabel("GiB; sum of per-GPU peaks")
    axes[2].set_ylim(0, 21)
    axes[2].legend(fontsize=8, loc="lower right")
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.15)
        axis.set_axisbelow(True)
    fig.suptitle("Qwen3.5-9B BF16 · five NTU mesh clips · batch 1 · 2 × RTX 4090 D")
    fig.savefig(output / "performance.png", dpi=180)
    fig.savefig(output / "performance.svg")
    plt.close(fig)
    sections = []
    for mode, caption in (
        ("fixed_64", "固定生成 64 tokens（公平计算量对照）"),
        ("direct_eos", "实际 Direct 分类（遇 EOS 停止）"),
    ):
        data = summary["modes"][mode]
        full, drop = (data["conditions"][condition] for condition in conditions)
        rows = [
            (
                "每条视频 FLOPs 估计 / TFLOPs",
                full["mean_flops"] / 1e12,
                drop["mean_flops"] / 1e12,
            ),
            (
                "模型吞吐量 / videos/s",
                full["model_videos_per_second"],
                drop["model_videos_per_second"],
            ),
            (
                "含 processor/H2D 吞吐量 / videos/s",
                full["decoded_images_to_output_videos_per_second"],
                drop["decoded_images_to_output_videos_per_second"],
            ),
            (
                "模型总延迟 / s",
                full["mean_clip_median_seconds"]["model_total"],
                drop["mean_clip_median_seconds"]["model_total"],
            ),
            (
                "Prefill 完成 / s",
                full["mean_clip_median_seconds"]["model_prefill_completion"],
                drop["mean_clip_median_seconds"]["model_prefill_completion"],
            ),
            (
                "缓存解码 / tokens/s",
                full["cached_decode_tokens_per_second"],
                drop["cached_decode_tokens_per_second"],
            ),
            (
                "平均峰值 allocated / GiB",
                full["mean_sum_per_gpu_peak_allocated_gib"],
                drop["mean_sum_per_gpu_peak_allocated_gib"],
            ),
            (
                "平均新增峰值 / GiB",
                full["mean_additional_above_resident_gib"],
                drop["mean_additional_above_resident_gib"],
            ),
        ]
        table = "".join(
            f"<tr><td>{name}</td><td>{a:.4f}</td><td>{b:.4f}</td></tr>"
            for name, a, b in rows
        )
        clip_rows = "".join(
            f"<tr><td>{r['sequence_id']}</td><td>{r['condition']}</td><td>{r['visual_tokens']}</td>"
            f"<td>{r['generated_tokens']}</td><td>{r['flops_total'] / 1e12:.3f}</td>"
            f"<td>{r['median_seconds']['model_total']:.3f}</td>"
            f"<td>{r['iqr_model_seconds'][0]:.3f}–{r['iqr_model_seconds'][1]:.3f}</td>"
            f"<td>{r['peak_allocated_gib_per_gpu'][0]:.3f} / {r['peak_allocated_gib_per_gpu'][1]:.3f}</td></tr>"
            for r in data["clips"]
        )
        sections.append(
            f"<h2>{caption}</h2><div class='scroll'><table><tr><th>指标</th><th>不裁剪</th><th>裁剪</th></tr>{table}</table></div>"
            f"<details><summary>逐视频结果及计时 IQR</summary><div class='scroll'><table><tr><th>视频</th><th>Condition</th><th>视觉 tokens</th><th>输出 tokens</th><th>TFLOPs</th><th>模型延迟 / s</th><th>IQR / s</th><th>GPU0 / GPU1 峰值 GiB</th></tr>{clip_rows}</table></div></details>"
        )
    protocol = html.escape(
        json.dumps(contract["protocol"], indent=2, ensure_ascii=False)
    )
    document = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NTU mesh token dropping: performance</title><style>body{{font:16px/1.65 system-ui;color:#223044;max-width:1160px;margin:32px auto;padding:0 16px;background:#f6f8fb}}h1,h2{{line-height:1.25}}img{{width:100%;background:white;border-radius:12px}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{text-align:left;padding:9px 12px;border-bottom:1px solid #dfe4ec}}.scroll{{overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:16px}}details{{margin:18px 0}}a{{color:#1769a6}}</style>
<h1>Qwen3.5-9B：裁剪背景 token 的性能影响</h1><p>同样五条 NTU mesh 视频、原 Direct prompt、每条 12 帧，HF BF16 / SDPA / batch 1。每个 condition 与模式预热两次、测量五次；每条取中位数，再在五条视频上汇总。所有实际分类回答与先前实验完全一致。</p>
<p><strong>固定 64 输出 token：FLOPs 估计 −{comparison["flops_removed_fraction"] * 100:.2f}%，模型吞吐量 ×{comparison["model_throughput_ratio"]:.2f}，prefill 完成速度 ×{comparison["prefill_completion_speedup"]:.2f}；总峰值 allocated −{comparison["peak_allocated_removed_fraction"] * 100:.2f}%，推理新增峰值 −{comparison["transient_allocated_removed_fraction"] * 100:.2f}%。</strong>逐 token 解码仍约 {values[0]["cached_decode_tokens_per_second"]:.1f} tokens/s。</p>
<img src="performance.png" alt="FLOPs、固定长度延迟和峰值显存对比">{"".join(sections)}
<h2>测量范围</h2><p>FLOPs 是算子级算术估计，乘加算两次；注意力使用完整 QK/AV 矩阵计数，包含 causal triangle。额外统计线性注意力递归中的基本浮点运算与归约；不计融合激活、归一化、softmax、超越函数及内存/索引操作。FLOP 分析单独执行，未混入计时。</p>
<p>固定长度模式在 EOS 后仍继续生成，专用于计算量对照。实际 Direct 模式按 EOS 停止，回答长度不同会影响吞吐量。吞吐量不包含模型加载、磁盘/PNG 解码、mesh 提取或渲染。峰值是两卡各自 PyTorch allocated 峰值之和，是同时占用总量的上界；包含模型权重，不等于 reserved 或 nvidia-smi 占用。</p>
<p><a href="../paired_direct_v2/report.html">五条视频及分类输出对照</a> · <a href="summary.json">汇总 JSON</a> · <a href="measurements.jsonl">原始测量</a> · <a href="contract.json">完整合同与代码哈希</a> · <a href="performance.svg">矢量图</a></p><details><summary>可复现协议</summary><pre>{protocol}</pre></details></html>"""
    (output / "report.html").write_text(document)
    print(output / "report.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-name", default="performance_v2")
    args = parser.parse_args()
    render(args.root, args.run_name)


if __name__ == "__main__":
    main()
