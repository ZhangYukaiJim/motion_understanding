"""Audit complete progressive ToMe runs and export accuracy/cost tradeoff figures."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    validate_manifest,
)
from motion_understanding.inference.ntu_mesh_tome_evaluation import (
    accuracy_conditions,
    accuracy_summary,
    audit_performance,
    performance_conditions,
    trial_conditions,
    validate_coverage,
    validate_tome_counts,
)
from motion_understanding.inference.qwen_mesh_tome import PROTOCOL
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from queue_ntu_mesh_tome import verify_preflight_inputs, verify_snapshot
from run_ntu_mesh_token_drop import parse_response
from summarize_ntu_token_drop_full import exact_label_field
from tome_performance_reference import combine_performance, validate_reference


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def require_parity(receipt):
    for name in (
        "native_vision_exact",
        "native_generation_exact",
        "baseline_response_exact",
        "tome_zero_vision_exact",
        "tome_zero_logits_exact",
        "tome_zero_fixed64_exact",
        "custom_attention_native_exact",
        "pre_rope_key_metric_exact",
    ):
        if receipt.get(name) is not True:
            raise ValueError(f"Real checkpoint parity incomplete: {name}")
    if receipt["prefill_logits_max_abs_error"] != 0:
        raise ValueError("Native logits parity differs")


def shared(contract):
    return {
        **{
            k: contract[k]
            for k in (
                "config_sha256",
                "snapshot_manifest_sha256",
                "input",
                "generation",
                "prompt_sha256",
                "protocol",
                "baseline_protocol",
                "fresh_baseline_accuracy",
                "source_manifest_sha256",
                "inventory_sha256",
                "baseline_predictions_sha256",
                "torch",
                "transformers",
                "backend_source_sha256",
                "backend_fast_kernels",
            )
        },
        "model": {k: v for k, v in contract["model"].items() if k != "device_map"},
        "historical_performance_reference_sha256": contract.get(
            "historical_performance_reference_sha256"
        ),
    }


def summarize(config_file):
    config = read(config_file)
    root, source_root, pilot_root = (
        Path(config[k]) for k in ("output_root", "source_root", "pilot_root")
    )
    verify_snapshot(root)
    verify_preflight_inputs(root)
    requested = trial_conditions(config)
    measured_conditions = performance_conditions(config)
    evaluated = accuracy_conditions(config)
    source = read(source_root / "source_contract.json")
    manifest_file = Path(source["source_manifest"])
    if file_hash(manifest_file) != source["source_manifest_sha256"]:
        raise ValueError("Original manifest changed")
    clips = validate_manifest(read(manifest_file))
    baseline_file = source_root / "four_conditions_v1/predictions.jsonl"
    baseline_contract = read(source_root / "four_conditions_v1/contract.json")
    if read(source_root / "four_conditions_v1/status.json")["state"] != "complete":
        raise ValueError("Reused baseline is incomplete")
    historical = rows(baseline_file)
    records = [
        r
        for r in historical
        if r["condition"] in requested and r["condition"] not in evaluated
    ]
    provenance, receipts = None, []
    for index in range(config["workers"]):
        directory = root / f"accuracy_worker_{index}"
        contract = read(directory / "contract.json")
        status = read(directory / "status.json")
        if status["state"] != "complete" or contract["worker"] != {
            "index": index,
            "count": config["workers"],
        }:
            raise ValueError("Worker incomplete or wrong partition")
        if (
            contract["conditions"] != list(evaluated)
            or contract["protocol"] != PROTOCOL
        ):
            raise ValueError("Worker condition protocol differs")
        current = shared(contract)
        if provenance is None:
            provenance = current
        elif current != provenance:
            raise ValueError("Worker model/input/runtime/source contracts differ")
        if contract["baseline_predictions_sha256"] != file_hash(baseline_file):
            raise ValueError("Reused accuracy baseline changed")
        require_parity(read(directory / "parity.json"))
        subset = [c for i, c in enumerate(clips) if i % config["workers"] == index]
        worker_rows = rows(directory / "predictions.jsonl")
        validate_coverage(subset, worker_rows, evaluated)
        if status["completed_clips"] != len(subset) or status["predictions"] != len(
            worker_rows
        ):
            raise ValueError("Worker completion marker disagrees with outputs")
        for row in worker_rows:
            if row["condition"].startswith("tome_r"):
                validate_tome_counts(
                    row["token_counts"], r=int(row["condition"][6:]), depth=27
                )
        records.extend(worker_rows)
        receipts.append(
            {
                "worker": index,
                "predictions_sha256": file_hash(directory / "predictions.jsonl"),
                "contract_sha256": file_hash(directory / "contract.json"),
            }
        )
    for key in (
        "model",
        "input",
        "generation",
        "prompt_sha256",
        "source_manifest_sha256",
        "torch",
        "transformers",
    ):
        if provenance[key] != baseline_contract[key]:
            raise ValueError(f"Reused baseline differs in {key}")
    if provenance["config_sha256"] != file_hash(config_file) or provenance[
        "snapshot_manifest_sha256"
    ] != file_hash(root / "snapshot_manifest.json"):
        raise ValueError("Executed config/source manifest differs from the report")
    if provenance["inventory_sha256"] != source["inventory_sha256"]:
        raise ValueError("Frame inventory differs")
    indexed = validate_coverage(clips, records, requested)
    historical_indexed = {(r["sequence_id"], r["condition"]): r for r in historical}
    repeat_agreement = {
        condition: {
            "decoded_responses_exact": 0,
            "clips": len(clips),
            "source": str(baseline_file),
        }
        for condition in requested
        if not condition.startswith("tome_r")
    }
    for clip in clips:
        full = indexed[clip["sequence_id"], "full"]
        if (
            full["frame_hashes"]
            != historical_indexed[clip["sequence_id"], "full"]["frame_hashes"]
        ):
            raise ValueError(
                "Fresh input hashes differ from original historical frames"
            )
        for condition in repeat_agreement:
            current = indexed[clip["sequence_id"], condition]
            previous = historical_indexed[clip["sequence_id"], condition]
            repeat_agreement[condition]["decoded_responses_exact"] += (
                current["response"] == previous["response"]
            )
            if (
                previous.get("image_grid_thw") is not None
                and current["image_grid_thw"] != previous["image_grid_thw"]
            ) or current["token_counts"] != previous["token_counts"]:
                raise ValueError("Repeated baseline grid or token selection differs")
            if (
                condition == "cropped_input"
                and current["crop_metadata"] != previous["crop_metadata"]
            ):
                raise ValueError(
                    "Fresh crop boxes differ from independently audited original boxes"
                )
        for condition in requested[1:]:
            row = indexed[clip["sequence_id"], condition]
            if row["frame_hashes"] != full["frame_hashes"]:
                raise ValueError("Conditions used different original image hashes")
            if (
                condition.startswith("tome_r")
                and row["token_counts"]["frame_vision_tokens_full"]
                != full["token_counts"]["frame_vision_tokens_full"]
            ):
                raise ValueError("ToMe input grid differs from full")
    secondary = []
    for row in records:
        parsed = parse_response(row["response"], source["action_labels"])
        if any(row[k] != parsed[k] for k in parsed) or row["correct"] != (
            parsed["parsed_label"] == row["action"]
        ):
            raise ValueError("Saved primary parser/correctness differs")
        label = exact_label_field(row["response"], source["action_labels"])
        secondary.append(
            {**row, "parsed_label": label, "correct": label == row["action"]}
        )
    summary = accuracy_summary(clips, records, requested)
    summary["secondary_exact_label_field"] = accuracy_summary(
        clips, secondary, requested
    )
    summary["conditions_order"] = requested
    summary["historical_baseline_repeat_agreement"] = repeat_agreement
    summary["provenance"] = provenance
    summary["historical_accuracy_reference"] = {
        "path": str(baseline_file),
        "sha256": file_hash(baseline_file),
        "reused_conditions": [c for c in requested if c not in evaluated],
        "fresh_conditions": evaluated,
    }
    perf_dir = root / "performance"
    if read(perf_dir / "status.json")["state"] != "complete":
        raise ValueError("Performance benchmark incomplete")
    performance_contract = read(perf_dir / "contract.json")
    placement = read(root / "performance_placement.json")
    if config.get("placement", "two_gpu") == "single_gpu" and (
        len(placement["gpu_indices"]) != 1
        or performance_contract["model"]["device_map"]
        != {"": placement["gpu_indices"][0]}
    ):
        raise ValueError("Performance did not place the complete model on one GPU")
    if performance_contract["gpu_indices"] != placement["gpu_indices"]:
        raise ValueError("Performance placement changed between queue and worker")
    if shared(performance_contract) != provenance or performance_contract[
        "conditions"
    ] != list(measured_conditions):
        raise ValueError("Accuracy and performance experiment contracts differ")
    pilot = read(pilot_root / "source_contract.json")
    parity = read(perf_dir / "parity.json")
    if set(parity) != {c["sequence_id"] for c in pilot["clips"]}:
        raise ValueError("Real parity missing from a performance clip")
    for receipt in parity.values():
        require_parity(receipt)
    performance_records = rows(perf_dir / "measurements.jsonl")
    audit_performance(
        performance_records,
        [c["sequence_id"] for c in pilot["clips"]],
        measured_conditions,
        config["warmups"],
        config["repeats"],
        ("fixed_64", "direct_eos"),
    )
    for row in performance_records:
        if (
            row["gpu_indices"] != performance_contract["gpu_indices"]
            or len(row["peak_allocated_gib_per_gpu"])
            != len(performance_contract["gpu_indices"])
            or len(row["peak_reserved_gib_per_gpu"])
            != len(performance_contract["gpu_indices"])
        ):
            raise ValueError("Performance records differ in selected GPU placement")
        if row["condition"].startswith("tome_r"):
            validate_tome_counts(
                row["token_counts"], r=int(row["condition"][6:]), depth=27
            )
    performance = read(perf_dir / "summary.json")
    if performance["measurements_sha256"] != file_hash(perf_dir / "measurements.jsonl"):
        raise ValueError("Performance raw measurements changed")
    if config.get("historical_performance_root"):
        validate_reference(
            config, performance_contract, read(perf_dir / "hardware.json")["before"]
        )
        performance = combine_performance(config, performance)
    output = root / "report"
    output.mkdir(exist_ok=True)
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "performance_summary.json", performance)
    atomic_json(
        output / "validation.json",
        {
            "state": "complete",
            "clips": len(clips),
            "responses": len(records),
            "unique_complete_coverage": True,
            "raw_responses_reparsed": True,
            "source_mass_and_schedule_verified": True,
            "all_conditions_share_original_frame_hashes": True,
            "frozen_execution_source_verified": True,
            "real_native_parity_verified": True,
            "worker_receipts": receipts,
            "performance_sha256": file_hash(perf_dir / "summary.json"),
        },
    )
    render(output, summary, performance, requested)
    atomic_json(
        output / "status.json",
        {"state": "complete", "clips": len(clips), "responses": len(records)},
    )
    print(json.dumps(summary["conditions"]), flush=True)


def render(output, summary, performance, requested):
    labels = {
        "full": "Full",
        "mesh_only_tokens": "Drop",
        "cropped_input": "Crop",
        "background_merge": "Background pool",
        **{
            c: c.replace("tome_r", "ToMe r=")
            for c in requested
            if c.startswith("tome_r")
        },
    }
    color_map = {
        "full": "#3275ac",
        "mesh_only_tokens": "#df9650",
        "background_merge": "#69798a",
        "cropped_input": "#2b9b86",
    }
    color_map.update(
        zip(
            (c for c in requested if c.startswith("tome_r")),
            ("#9775bd", "#8061b7", "#6849ad", "#4f3293"),
        )
    )
    colors = [color_map[c] for c in requested]
    single = len(performance["gpu_indices"]) == 1
    memory_label = (
        "GPU peak allocated (GiB)" if single else "Sum of GPU allocated peaks (GiB)"
    )
    scope_text = (
        "All accuracy conditions use fresh single-GPU inference."
        if summary["provenance"]["fresh_baseline_accuracy"]
        else "Baseline accuracy reuses verified historical responses; ToMe uses fresh inference."
    )
    performance_scope_text = (
        "ToMe performance is freshly measured; full/drop/crop/background-pooling costs reuse the audited historical two-GPU benchmark. These are matched-protocol measurements from separate sessions. Driver versions differ: historical 580.173.02, fresh 580.178.04."
        if performance.get("historical_reference")
        else f"All {len(requested)} performance conditions are freshly measured."
    )
    placement_text = (
        "one selected RTX 4090D GPU for all conditions"
        if single
        else "two RTX 4090D GPUs"
    )
    fixed = performance["modes"]["fixed_64"]["conditions"]
    data = []
    for condition in requested:
        accuracy, p = summary["conditions"][condition], fixed[condition]
        data.append(
            {
                "condition": condition,
                "accuracy_percent": accuracy["accuracy"] * 100,
                "exact_label_accuracy_percent": summary["secondary_exact_label_field"][
                    "conditions"
                ][condition]["accuracy"]
                * 100,
                "mean_visual_tokens": accuracy["visual_tokens"] / summary["clips"],
                "tflops": p["mean_flops"] / 1e12,
                "model_videos_per_second": p["model_videos_per_second"],
                "inclusive_videos_per_second": p[
                    "decoded_images_to_output_videos_per_second"
                ],
                "summed_gpu_peak_allocated_gib": p[
                    "mean_sum_per_gpu_peak_allocated_gib"
                ],
            }
        )
    with (output / "comparison.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8), layout="constrained")
    for ax, key, title in zip(
        axes,
        (
            "accuracy_percent",
            "tflops",
            "model_videos_per_second",
            "summed_gpu_peak_allocated_gib",
        ),
        (
            "NTU JSON accuracy (%)",
            "Arithmetic cost (TFLOPs)",
            "Model throughput (videos/s)",
            memory_label,
        ),
    ):
        values = [row[key] for row in data]
        bars = ax.bar(range(len(data)), values, color=colors[: len(data)])
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set_xticks(
            range(len(data)), [labels[c] for c in requested], rotation=40, ha="right"
        )
        ax.set_ylim(0, max(values) * 1.17)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Qwen3.5-9B BF16 · accuracy: 3,291 NTU clips · cost: 5 clips, fixed 64 outputs"
    )
    for extension in ("png", "svg"):
        fig.savefig(output / f"comparison.{extension}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    for ax, key, title in zip(
        axes,
        ("tflops", "model_videos_per_second", "summed_gpu_peak_allocated_gib"),
        ("TFLOPs", "Model videos/s", memory_label),
    ):
        for row, color in zip(data, colors):
            ax.scatter(row[key], row["accuracy_percent"], color=color, s=55)
            ax.annotate(
                labels[row["condition"]],
                (row[key], row["accuracy_percent"]),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=9,
            )
        tome = [r for r in data if r["condition"].startswith("tome_r")]
        ax.plot(
            [r[key] for r in tome],
            [r["accuracy_percent"] for r in tome],
            color="#8061b7",
            alpha=0.5,
        )
        ax.set_xlabel(title)
        ax.set_ylabel("NTU JSON accuracy / %")
        ax.grid(alpha=0.2)
        ax.margins(0.2)
    fig.suptitle("Progressive group-constrained ToMe accuracy/cost tradeoff")
    for extension in ("png", "svg"):
        fig.savefig(output / f"tradeoff.{extension}", dpi=180)
    plt.close(fig)
    table = "".join(
        "<tr><td>"
        + html.escape(labels[r["condition"]])
        + "</td>"
        + "".join(
            f"<td>{value:.3f}</td>" for key, value in r.items() if key != "condition"
        )
        + "</tr>"
        for r in data
    )
    headings = "".join(f"<th>{html.escape(k)}</th>" for k in data[0])
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NTU progressive ToMe</title>
<style>body{{font:16px/1.6 system-ui;max-width:1400px;margin:30px auto;padding:0 16px;color:#213248}}img{{width:100%}}table{{border-collapse:collapse}}td,th{{padding:9px;border-bottom:1px solid #ccd}}.scroll{{overflow:auto}}pre{{white-space:pre-wrap}}</style>
<h1>Qwen3.5-9B progressive ToMe</h1><p>Original NTU60 48/12 held-out actions, cross-subject test, all 3,291 clips, 12 original images, unchanged Direct prompt. {scope_text} {performance_scope_text} Cost measurements use five matched clips and {placement_text}.</p>
<p>Similarity-driven merging after attention and before MLP, independently per frame. r is groups removed per layer, capped at half the remaining groups. Matching uses head-averaged unrotated K; weighted pooling preserves four native merger slots, source mass and position centroids. Proportional vision attention uses log(source mass). This is a group-constrained Qwen adaptation of <a href="https://arxiv.org/abs/2210.09461">ToMe</a>. The historical background-mask pooling condition is separate.</p>
<img src="comparison.png" alt="Accuracy FLOPs throughput and peak memory"><div class="scroll"><table><tr>{headings}</tr>{table}</table></div><img src="tradeoff.png" alt="Accuracy cost tradeoff">
<p>Accuracy: greedy EOS stopping, maximum 192 outputs; primary JSON parser and secondary exact quoted label field remain separate, invalid answers stay in denominator. Performance: batch one, {placement_text}, 2 warmups/5 repeats, fixed64 = prefill + 63 cached calls. EOS throughput is stored separately. FLOPs are untimed arithmetic estimates with documented kernel exclusions. Memory follows {html.escape(performance["memory_convention"])}. Model and crop/processor/H2D-inclusive throughput are separate. Five clips do not estimate full-test average cost; descriptive paired statistics do not establish population confidence.</p>
<p><a href="comparison.csv">CSV</a> · <a href="summary.json">Accuracy and paired statistics</a> · <a href="performance_summary.json">Both performance modes</a> · <a href="validation.json">Audit</a></p>
<details><summary>Protocol</summary><pre>{html.escape(json.dumps(PROTOCOL, indent=2))}</pre></details></html>"""
    (output / "report.html").write_text(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.config)


if __name__ == "__main__":
    main()
