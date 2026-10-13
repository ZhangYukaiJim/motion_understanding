"""Validate and report four conditions on exactly the original NTU test clips."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motion_understanding.inference.ntu_mesh_token_condition_evaluation import (
    four_condition_summary,
    validate_condition_coverage,
)
from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    validate_manifest,
)
from motion_understanding.inference.qwen_mesh_token_conditions import (
    CONDITIONS,
    NEW_CONDITIONS,
    PROTOCOL,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from run_ntu_mesh_token_drop import parse_response
from summarize_ntu_token_drop_full import exact_label_field


LABELS = ("Full", "Token drop", "Background merge", "Cropped input")
COLORS = ("#3478b8", "#e59d54", "#8c6cb0", "#309882")


def worker_shared(contract):
    result = {
        key: contract[key]
        for key in (
            "input",
            "generation",
            "new_condition_protocol",
            "conditions",
            "source_manifest_sha256",
            "frame_inventory_sha256",
            "prompt_sha256",
            "baseline_predictions_sha256",
            "scope",
            "torch",
            "transformers",
        )
    }
    result["model"] = {k: v for k, v in contract["model"].items() if k != "device_map"}
    result["code_sha256"] = {
        Path(path).name: digest for path, digest in contract["code_sha256"].items()
    }
    return result


def render(output, summary, performance):
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    values = [[summary["conditions"][c]["accuracy"] * 100 for c in CONDITIONS]]
    fixed = performance["modes"]["fixed_64"]["conditions"]
    values.extend(
        [
            [fixed[c][key] / divisor for c in CONDITIONS]
            for key, divisor in (
                ("mean_flops", 1e12),
                ("model_videos_per_second", 1),
                ("mean_sum_per_gpu_peak_allocated_gib", 1),
            )
        ]
    )
    for ax, data, title in zip(
        axes,
        values,
        (
            "NTU accuracy / %",
            "Arithmetic FLOPs / TFLOPs",
            "Model throughput / videos/s",
            "Sum of GPU allocated peaks / GiB",
        ),
    ):
        bars = ax.bar(np.arange(4), data, color=COLORS)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xticks(np.arange(4), LABELS, rotation=30, ha="right")
        ax.set_ylim(0, max(data) * 1.18)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Qwen3.5-9B BF16 · accuracy: 3,291 NTU clips · performance: 5 matched clips, fixed 64 outputs"
    )
    fig.savefig(output / "comparison.png", dpi=180)
    fig.savefig(output / "comparison.svg")
    plt.close(fig)
    for metric, data, title in (
        ("accuracy", summary, "Primary: unchanged JSON parser"),
        (
            "accuracy_label_field",
            summary["secondary_label_field_metric"],
            "Secondary: exact quoted label field",
        ),
    ):
        fig, ax = plt.subplots(figsize=(13, 5.5), layout="constrained")
        x = np.arange(len(data["per_class"]))
        for i, (condition, label, color) in enumerate(zip(CONDITIONS, LABELS, COLORS)):
            ax.bar(
                x + (i - 1.5) * 0.2,
                [row[condition]["accuracy"] * 100 for row in data["per_class"]],
                0.2,
                label=label,
                color=color,
            )
        ax.set_xticks(
            x, [r["action"] for r in data["per_class"]], rotation=35, ha="right"
        )
        ax.set_ylim(0, 100)
        ax.set_ylabel("Action accuracy / %")
        ax.set_title(
            f"Qwen3.5-9B BF16 · NTU60 48/12 CS held-out · 3,291 clips\n{title}"
        )
        ax.legend(ncol=4)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        fig.savefig(output / f"{metric}.png", dpi=180)
        fig.savefig(output / f"{metric}.svg")
        plt.close(fig)
    overview = ""
    for condition, label in zip(CONDITIONS, LABELS):
        r = summary["conditions"][condition]
        secondary = summary["secondary_label_field_metric"]["conditions"][condition]
        p = fixed[condition]
        overview += f"<tr><td>{label}</td><td>{r['correct']}/3291 ({r['accuracy'] * 100:.2f}%)</td><td>{secondary['accuracy'] * 100:.2f}%</td><td>{p['mean_flops'] / 1e12:.3f}</td><td>{p['model_videos_per_second']:.3f}</td><td>{p['decoded_images_to_output_videos_per_second']:.3f}</td><td>{p['mean_sum_per_gpu_peak_allocated_gib']:.3f}</td></tr>"
    per_class = "".join(
        f"<tr><td>{html.escape(row['action'])}</td><td>{row['total']}</td>"
        + "".join(f"<td>{row[c]['accuracy'] * 100:.2f}%</td>" for c in CONDITIONS)
        + "</tr>"
        for row in summary["per_class"]
    )
    document = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NTU four-condition mesh-token experiment</title>
<style>body{{font:16px/1.65 system-ui;color:#223044;max-width:1200px;margin:32px auto;padding:0 16px;background:#f6f8fb}}img{{width:100%}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #dfe4ec}}.scroll{{overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style>
<h1>NTU mesh 输入：Full / Drop / Merge / Crop</h1><p>相同 Qwen3.5-9B BF16、原 Direct prompt、12 帧、48/12 action split、cross-subject 的 12 个 held-out 动作。全部 3,291 条视频，每条四条件；无新增排除，错误格式回答留在分母中。Full / drop 复用已完成且校验过的原始输出；merge / crop 新运行。</p>
<img src="comparison.png" alt="四条件准确率、FLOPs、吞吐、显存比较"><div class="scroll"><table><tr><th>Condition</th><th>JSON accuracy</th><th>Exact-label accuracy</th><th>TFLOPs</th><th>model videos/s</th><th>incl. crop/processor videos/s</th><th>Peak GiB</th></tr>{overview}</table></div>
<p>性能重新测量相同五条视频，batch one，两 RTX 4090 D GPUs，2 warmups / 5 repeats，固定输出 64 tokens = prefill + 63 cached forwards。FLOPs 为单独非计时 pass 的算术估计；显存为含权重的各 GPU 最大 PyTorch allocated 之和，不是同时的总峰值或 reserved 显存。准确率采用 EOS 停止、上限 192 tokens；性能五条视频不是完整测试集的平均成本。</p>
<p>Crop 在当前 CPU 裁剪实现下，含裁剪/processor/H2D 吞吐低于 full；模型时间和含预处理时间分开比较。Merge：每帧纯背景 2×2 merger groups 按四个 slot 分别平均，形成一个背景 group，并在全部 vision attention 层使用 log(token size) bias；原生 merger 生成一个背景 LM token。背景坐标为源位置的均值，mesh 与文字坐标保留。属于参考 <a href="https://arxiv.org/abs/2210.09461">ToMe</a> 的 mask 合并消融。Crop：每帧所有非黑像素的紧外接矩形，包含所有人、无边距，native processor 保持各帧独立尺寸。</p>
<p>全黑帧共 198 张、涉及 46 条视频：merge 保留每帧一个背景 token；crop 保留原始黑图。所有视频都保留。历史 Ollama Q4_K_M 73.96% 是不同后端的参考值。</p>
<img src="accuracy.png" alt="各动作四条件准确率"><div class="scroll"><table><tr><th>Action</th><th>N</th>{"".join(f"<th>{label}</th>" for label in LABELS)}</tr>{per_class}</table></div>
<details><summary>Exact label field metric</summary><img src="accuracy_label_field.png" alt="独立 exact label 字段准确率"></details>
<p><a href="summary.json">全部指标与配对统计</a> · <a href="predictions.jsonl">13,164 条真实输出</a> · <a href="performance_summary.json">性能完整汇总</a> · <a href="comparison.svg">SVG 图</a> · <a href="validation.json">覆盖与校验记录</a></p>
<details><summary>Condition protocol</summary><pre>{html.escape(json.dumps(PROTOCOL, indent=2, ensure_ascii=False))}</pre></details></html>"""
    (output / "report.html").write_text(document)


def summarize(args):
    root = args.root
    source = json.loads((root / "source_contract.json").read_text())
    manifest = Path(source["source_manifest"])
    if file_hash(manifest) != source["source_manifest_sha256"]:
        raise ValueError("Original manifest changed")
    clips = validate_manifest(json.loads(manifest.read_text()))
    baseline_file = root / "paired_full_v1" / "predictions.jsonl"
    baseline_contract = json.loads(
        (root / "paired_full_v1" / "contract.json").read_text()
    )["shared"]
    records = list(map(json.loads, baseline_file.read_text().splitlines()))
    shared, receipts = None, []
    partition = set()
    for worker in args.worker:
        directory = root / worker
        status = json.loads((directory / "status.json").read_text())
        contract = json.loads((directory / "contract.json").read_text())
        if (
            status["state"] != "complete"
            or contract["scope"]
            != "original official-valid NTU60 48/12 cross-subject held-out test"
        ):
            raise ValueError("Require completed full-test workers")
        if (
            contract["baseline_predictions_sha256"] != file_hash(baseline_file)
            or contract["source_manifest_sha256"] != source["source_manifest_sha256"]
            or contract["frame_inventory_sha256"] != source["inventory_sha256"]
        ):
            raise ValueError("Worker input or baseline provenance differs")
        current = worker_shared(contract)
        if shared is None:
            shared = current
        elif current != shared:
            raise ValueError("Worker model/runtime/code/condition contracts differ")
        index, count = contract["worker"]["index"], contract["worker"]["count"]
        if index in partition:
            raise ValueError("Duplicate worker partition")
        partition.add(index)
        rows = list(
            map(json.loads, (directory / "predictions.jsonl").read_text().splitlines())
        )
        expected = {
            (c["sequence_id"], condition)
            for i, c in enumerate(clips)
            if i % count == index
            for condition in NEW_CONDITIONS
        }
        if {(r["sequence_id"], r["condition"]) for r in rows} != expected or len(
            rows
        ) != len(expected):
            raise ValueError("Worker coverage differs from its manifest partition")
        for path, digest in contract["code_sha256"].items():
            if file_hash(directory / "code_snapshots" / Path(path).name) != digest:
                raise ValueError("Worker execution snapshot hash differs")
        receipts.append(
            {
                "worker": worker,
                "contract_sha256": file_hash(directory / "contract.json"),
                "predictions_sha256": file_hash(directory / "predictions.jsonl"),
                "partition": contract["worker"],
            }
        )
        records.extend(rows)
    validate_condition_coverage(clips, records)
    for key in ("input", "generation", "torch", "transformers", "prompt_sha256"):
        if shared[key] != baseline_contract[key]:
            raise ValueError(f"Saved baseline differs in {key}")
    baseline_model = {
        k: v for k, v in baseline_contract["model"].items() if k != "device_map"
    }
    if shared["model"] != baseline_model:
        raise ValueError("Saved baseline checkpoint/precision differs")
    indexed = {(r["sequence_id"], r["condition"]): r for r in records}
    audit_receipt = json.loads((root / "conditions_input_audit.json").read_text())
    audit_file = root / "conditions_input_audit.jsonl"
    if (
        audit_receipt["state"] != "complete"
        or file_hash(audit_file) != audit_receipt["audit_jsonl_sha256"]
    ):
        raise ValueError("Independent input/crop audit incomplete or changed")
    audit = {
        r["sequence_id"]: r
        for r in map(json.loads, audit_file.read_text().splitlines())
    }
    if set(audit) != {c["sequence_id"] for c in clips}:
        raise ValueError("Independent crop audit omitted original clips")
    for clip in clips:
        full = indexed[clip["sequence_id"], "full"]
        drop = indexed[clip["sequence_id"], "mesh_only_tokens"]
        merge = indexed[clip["sequence_id"], "background_merge"]
        crop = indexed[clip["sequence_id"], "cropped_input"]
        if crop["crop_metadata"] != audit[clip["sequence_id"]]["crop_metadata"]:
            raise ValueError(
                "Executed crops differ from independent tight bounding boxes"
            )
        for condition in CONDITIONS:
            if (
                indexed[clip["sequence_id"], condition]["frame_hashes"]
                != full["frame_hashes"]
            ):
                raise ValueError("Conditions used different source image hashes")
        count = merge["token_counts"]
        if (
            count["mesh_groups_omitted"]
            or count["vision_token_mass"] != full["token_counts"]["vision_tokens_full"]
        ):
            raise ValueError("Merge omitted foreground or lost token mass")
        expected_bg = [
            (a - b) // 4
            for a, b in zip(
                full["token_counts"]["frame_vision_tokens_full"],
                drop["token_counts"]["frame_vision_tokens_kept"],
            )
        ]
        if count["background_groups_per_frame"] != expected_bg or count[
            "background_tokens_per_frame"
        ] != [int(n > 0) for n in expected_bg]:
            raise ValueError(
                "Merge background inventory differs from original foreground mask"
            )
        if count["language_visual_tokens_kept"] != drop["token_counts"][
            "language_visual_tokens_kept"
        ] + sum(n > 0 for n in expected_bg):
            raise ValueError(
                "Merge did not retain exactly one background token per frame"
            )
    labels = source["action_labels"]
    secondary_rows = []
    for row in records:
        parsed = parse_response(row["response"], labels)
        if any(parsed[key] != row[key] for key in parsed) or row["correct"] != (
            parsed["parsed_label"] == row["action"]
        ):
            raise ValueError("Raw response parser/correctness differs")
        secondary_label = exact_label_field(row["response"], labels)
        secondary_rows.append(
            {
                **row,
                "parsed_label": secondary_label,
                "correct": secondary_label == row["action"],
            }
        )
    summary = four_condition_summary(clips, records)
    merge_identity = json.loads(
        (root / "conditions_merge_identity_parity.json").read_text()
    )
    if (
        not all(
            merge_identity[key]
            for key in (
                "native_vision_exact",
                "native_generation_exact",
                "saved_baseline_response_exact",
                "original_real_pixels_unchanged",
            )
        )
        or merge_identity["native_prefill_logits_max_abs_error"] != 0
    ):
        raise ValueError("Real merge all-keep identity parity failed")
    if (
        file_hash(root / "code_snapshots" / "merge_identity_probe.py")
        != merge_identity["probe_sha256"]
    ):
        raise ValueError("Merge identity probe source hash differs")
    summary["secondary_label_field_metric"] = four_condition_summary(
        clips, secondary_rows
    )
    summary["worker_receipts"] = receipts
    performance_dir = args.pilot_root / args.performance_run
    if json.loads((performance_dir / "status.json").read_text())["state"] != "complete":
        raise ValueError("Performance benchmark incomplete")
    performance = json.loads((performance_dir / "summary.json").read_text())
    performance_contract = json.loads((performance_dir / "contract.json").read_text())
    if (
        performance_contract["new_condition_protocol"]
        != shared["new_condition_protocol"]
    ):
        raise ValueError("Performance condition definitions differ")
    if performance_contract["prompt"] != contract["prompt"]:
        raise ValueError("Performance prompt differs")
    for path, digest in performance_contract["code_sha256"].items():
        if file_hash(performance_dir / "code_snapshots" / Path(path).name) != digest:
            raise ValueError("Performance execution source snapshot differs")
    performance_code = {
        Path(path).name: digest
        for path, digest in performance_contract["code_sha256"].items()
    }
    for name in (
        "qwen_mesh_token_conditions.py",
        "qwen_mesh_token_drop.py",
        "ntu_mesh_token_drop_evaluation.py",
    ):
        if performance_code[name] != shared["code_sha256"][name]:
            raise ValueError("Performance and accuracy core inference code differs")
    for key in ("model", "input", "torch", "transformers", "prompt_sha256"):
        value = performance_contract[key]
        if key == "model":
            value = {k: v for k, v in value.items() if k != "device_map"}
        if value != shared[key]:
            raise ValueError(f"Performance differs from accuracy in {key}")
    summary["performance_summary_sha256"] = file_hash(performance_dir / "summary.json")
    output = root / args.run_name
    output.mkdir(exist_ok=args.render_only)
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "contract.json", shared)
    atomic_json(output / "performance_summary.json", performance)
    (output / "predictions.jsonl").write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in sorted(
                records,
                key=lambda r: (r["sequence_id"], CONDITIONS.index(r["condition"])),
            )
        )
    )
    atomic_json(
        output / "validation.json",
        {
            "complete_unique_coverage": True,
            "original_clips": len(clips),
            "actual_responses": len(records),
            "raw_responses_reparsed": True,
            "execution_snapshot_hashes_verified": True,
            "independent_bbox_and_frame_hash_audit": audit_receipt,
            "all_merge_foreground_groups_and_token_mass_verified": True,
            "real_merge_identity_parity": merge_identity,
            "worker_receipts": receipts,
            "source_manifest_sha256": source["source_manifest_sha256"],
            "baseline_predictions_sha256": file_hash(baseline_file),
            "report_source_sha256": file_hash(Path(__file__)),
        },
    )
    render(output, summary, performance)
    atomic_json(
        output / "status.json",
        {"state": "complete", "clips": len(clips), "predictions": len(records)},
    )
    print(json.dumps(summary["conditions"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--worker", action="append", required=True)
    parser.add_argument("--performance-run", default="four_condition_performance_v1")
    parser.add_argument("--run-name", default="four_conditions_v1")
    parser.add_argument("--render-only", action="store_true")
    summarize(parser.parse_args())


if __name__ == "__main__":
    main()
