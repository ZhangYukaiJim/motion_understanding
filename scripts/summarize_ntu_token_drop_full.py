"""Verify complete worker coverage and render the official paired accuracy result."""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    paired_summary,
    validate_manifest,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


def exact_label_field(response, labels):
    """Secondary metric: quoted label field, independent of evidence JSON format.

    Does not repair JSON, scan arbitrary prose or change the saved primary
    parser. Multiple disagreeing label fields are invalid.
    """
    fields = re.findall(r'"label"\s*:\s*"([^"\n\r]+)"', response)
    normalized = {value.strip().casefold() for value in fields}
    if len(normalized) != 1:
        return None
    return next((label for label in labels if label.casefold() in normalized), None)


def summarize(args):
    source = json.loads((args.root / "source_contract.json").read_text())
    manifest_path = Path(source["source_manifest"])
    if file_hash(manifest_path) != source["source_manifest_sha256"]:
        raise ValueError("Official test manifest changed")
    clips = validate_manifest(json.loads(manifest_path.read_text()))
    records, contracts = [], []
    reference = None
    for worker in args.worker:
        directory = args.root / worker
        status = json.loads((directory / "status.json").read_text())
        if status["state"] != "complete":
            raise ValueError(f"Worker is not complete: {worker}")
        contract = json.loads((directory / "contract.json").read_text())
        shared = {
            key: contract[key]
            for key in (
                "input",
                "generation",
                "drop",
                "source_manifest_sha256",
                "frame_inventory_sha256",
                "prompt_sha256",
                "torch",
                "transformers",
            )
        }
        shared["model"] = {
            k: v for k, v in contract["model"].items() if k != "device_map"
        }
        shared["code_sha256"] = {
            Path(path).name: digest for path, digest in contract["code_sha256"].items()
        }
        if reference is None:
            reference = shared
        elif shared != reference:
            raise ValueError(
                "Workers used different model/input/prompt/code/runtime contracts"
            )
        contracts.append(
            {
                "worker": worker,
                "contract_sha256": file_hash(directory / "contract.json"),
                "placement": contract["model"]["device_map"],
                "partition": contract["worker"],
            }
        )
        for path in sorted((directory / "pairs").glob("*.json")):
            records.extend(json.loads(path.read_text()))
    summary = paired_summary(clips, records)
    labels = source["action_labels"]
    semantic_records = []
    for row in records:
        label = exact_label_field(row["response"], labels)
        semantic_records.append(
            {**row, "parsed_label": label, "correct": label == row["action"]}
        )
    secondary = paired_summary(clips, semantic_records)
    summary["secondary_exact_label_field"] = {
        "definition": "unambiguous quoted exact allowed label; ignores malformed evidence JSON; no prose guessing/repair/retry",
        "conditions": secondary["conditions"],
        "paired": secondary["paired"],
        "per_class": secondary["per_class"],
        "primary": "unchanged complete-JSON parser; malformed/unparsed answers remain incorrect",
    }
    historical_path = args.root / "source_reference" / "direct" / "predictions.jsonl"
    historical = [json.loads(line) for line in historical_path.read_text().splitlines()]
    if len(historical) != 3291 or sum(row["correct"] for row in historical) != 2434:
        raise ValueError("Historical reference is not 2434/3291")
    summary["historical_reference"] = {
        "backend": "Ollama Q4_K_M",
        "correct": 2434,
        "total": 3291,
        "accuracy": 2434 / 3291,
        "scope": "historical, separate from paired HF BF16",
    }
    summary["worker_contracts"] = contracts
    summary["shared_contract"] = reference
    summary["report_code_sha256"] = file_hash(__file__)
    output = args.root / args.run_name
    output.mkdir(exist_ok=args.render_only)
    atomic_json(output / "summary.json", summary)
    atomic_json(
        output / "contract.json",
        {
            "source_contract_sha256": file_hash(args.root / "source_contract.json"),
            "workers": contracts,
            "shared": reference,
        },
    )
    records.sort(key=lambda row: (row["sequence_id"], row["condition"]))
    (output / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records)
    )
    changes = summary["label_changes"]
    (output / "label_changes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in changes)
    )
    matrices = {}
    for condition in ("full", "mesh_only_tokens"):
        matrix = np.zeros((12, 13), dtype=np.int64)
        for row in records:
            if row["condition"] == condition:
                matrix[
                    labels.index(row["action"]),
                    labels.index(row["parsed_label"])
                    if row["parsed_label"] in labels
                    else 12,
                ] += 1
        matrices[condition] = matrix
    np.savez_compressed(
        output / "confusion_matrices.npz",
        labels=np.array(labels + ["invalid"]),
        **matrices,
    )
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    x = np.arange(12)
    for offset, condition, title, color in (
        (-0.19, "full", "Full", "#3478b8"),
        (0.19, "mesh_only_tokens", "Mesh tokens", "#e59d54"),
    ):
        ax.bar(
            x + offset,
            [r[condition]["accuracy"] * 100 for r in summary["per_class"]],
            0.38,
            label=title,
            color=color,
        )
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("Classification accuracy / %")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.set_title(
        "Qwen3.5-9B BF16 · NTU60 48/12 CS test · 3,291 clips\nPrimary: complete-JSON parser"
    )
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(output / "accuracy.png", dpi=180)
    fig.savefig(output / "accuracy.svg")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    for offset, condition, title, color in (
        (-0.19, "full", "Full", "#3478b8"),
        (0.19, "mesh_only_tokens", "Mesh tokens", "#e59d54"),
    ):
        ax.bar(
            x + offset,
            [r[condition]["accuracy"] * 100 for r in secondary["per_class"]],
            0.38,
            label=title,
            color=color,
        )
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel("Exact label-field accuracy / %")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.set_title(
        "Qwen3.5-9B BF16 · same 3,291 raw responses\nSecondary: explicit exact label, independent of evidence JSON formatting"
    )
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(output / "accuracy_label_field.png", dpi=180)
    fig.savefig(output / "accuracy_label_field.svg")
    plt.close(fig)
    full, drop = (
        summary["conditions"][condition] for condition in ("full", "mesh_only_tokens")
    )
    pair = summary["paired"]
    secondary_full, secondary_drop = (
        secondary["conditions"][condition] for condition in ("full", "mesh_only_tokens")
    )
    rows = "".join(
        f"<tr><td>{html.escape(r['action'])}</td><td>{r['total']}</td>"
        f"<td>{r['full']['correct']} ({r['full']['accuracy'] * 100:.2f}%)</td>"
        f"<td>{r['mesh_only_tokens']['correct']} ({r['mesh_only_tokens']['accuracy'] * 100:.2f}%)</td>"
        f"<td>{(r['mesh_only_tokens']['accuracy'] - r['full']['accuracy']) * 100:+.2f} pp</td></tr>"
        for r in summary["per_class"]
    )
    document = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NTU token drop: full accuracy</title>
<style>body{{font:16px/1.65 system-ui;color:#223044;max-width:1100px;margin:32px auto;padding:0 16px;background:#f6f8fb}}img{{width:100%}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #dfe4ec}}.scroll{{overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style>
<h1>完整 NTU Direct 测试：背景 token 裁剪</h1><p>原 48/12 动作划分、cross-subject 的 12 个 held-out 动作，原始 3,291 条 official-valid 测试视频，每条原来的 12 帧。模型 HF Qwen3.5-9B BF16，Direct prompt 不变，无 CoT/示例，greedy，遇 EOS 停止，上限 192 tokens。全部 6,582 次输出已完成；无新增数据排除。</p>
<p><strong>不裁剪：{full["correct"]}/3291 = {full["accuracy"] * 100:.4f}%；裁剪：{drop["correct"]}/3291 = {drop["accuracy"] * 100:.4f}%；变化 {pair["accuracy_difference_drop_minus_full"] * 100:+.4f} 个百分点。</strong></p>
<p>错误变正确 {pair["improved"]} 条，正确变错误 {pair["worsened"]} 条，标签发生变化 {pair["changed_labels"]} 条。不裁剪无效标签 {full["invalid_labels"]} 条，裁剪无效标签 {drop["invalid_labels"]} 条，均计为错误。</p>
<p>独立的标签字段指标（仅明确、无歧义的 <code>"label":"候选动作"</code>）：不裁剪 {secondary_full["correct"]}/3291 = {secondary_full["accuracy"] * 100:.4f}%；裁剪 {secondary_drop["correct"]}/3291 = {secondary_drop["accuracy"] * 100:.4f}%。此指标只将动作识别与 evidence JSON 格式错误分开；原始回答和主指标不变，未重新推理或修补 JSON。</p>
<img src="accuracy.png" alt="12 个 held-out 动作的成对准确率"><div class="scroll"><table><tr><th>动作</th><th>测试数量</th><th>不裁剪</th><th>裁剪</th><th>变化</th></tr>{rows}</table></div>
<details><summary>只比较明确的动作 label 字段</summary><img src="accuracy_label_field.png" alt="不计 evidence JSON 格式错误的动作标签准确率"></details>
<p>历史 Ollama Q4_K_M Direct 为 2434/3291 = 73.9593%，后端、精度和预处理与本次 HF BF16 不同；本次不裁剪是裁剪结果的直接基线。</p>
<p>Paired clip bootstrap 95% CI: [{pair["paired_clip_bootstrap_95_ci"][0] * 100:+.3f}, {pair["paired_clip_bootstrap_95_ci"][1] * 100:+.3f}] pp；McNemar exact p = {pair["mcnemar_exact_two_sided_p"]:.6g}。统计单位为 clip，未建模同一受试者或相机之间的相关性。</p>
<p><a href="summary.json">汇总与协议</a> · <a href="predictions.jsonl">所有实际回答</a> · <a href="label_changes.jsonl">标签变化案例</a> · <a href="confusion_matrices.npz">混淆矩阵</a> · <a href="accuracy.svg">矢量图</a></p><details><summary>模型与输入合同</summary><pre>{html.escape(json.dumps(reference, indent=2, ensure_ascii=False))}</pre></details></html>"""
    (output / "report.html").write_text(document)
    atomic_json(
        output / "status.json",
        {"state": "complete", "clips": len(clips), "predictions": len(records)},
    )
    print(
        json.dumps({"conditions": summary["conditions"], "paired": summary["paired"]}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worker", action="append", required=True)
    parser.add_argument("--run-name", default="paired_full_v1")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Rebuild report/metrics from existing raw worker outputs",
    )
    summarize(parser.parse_args())


if __name__ == "__main__":
    main()
