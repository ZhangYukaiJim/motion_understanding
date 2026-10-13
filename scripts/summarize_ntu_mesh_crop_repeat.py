"""Validate fresh Qwen3.5 full/crop repeats and compare model-size accuracy."""

from __future__ import annotations

import argparse
from collections import Counter
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motion_understanding.inference.ntu_mesh_crop_repeat_evaluation import (
    CONDITIONS,
    compare_repeat,
    crop_repeat_summary,
    validate_crop_repeat_coverage,
)
from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    validate_manifest,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from prepare_qwen_mesh_checkpoint import REVISIONS
from run_ntu_mesh_token_drop import parse_response
from summarize_ntu_token_drop_full import exact_label_field


def label_diagnostics(records):
    """Audit raw off-list strings without aliases, repairs, or rescoring."""
    result = {}
    for condition in CONDITIONS:
        off_list, by_action = Counter(), Counter()
        malformed = non_string = no_allowed = 0
        examples = []
        for row in records:
            if row["condition"] != condition or row["parsed_label"] is not None:
                continue
            no_allowed += 1
            text = row["response"]
            try:
                payload = json.loads(text[text.index("{") : text.rindex("}") + 1])
            except (ValueError, json.JSONDecodeError):
                malformed += 1
                continue
            candidate = payload.get("label") if isinstance(payload, dict) else None
            if not isinstance(candidate, str):
                non_string += 1
                continue
            off_list[candidate] += 1
            by_action[candidate, row["action"]] += 1
            if len(examples) < 5:
                examples.append(
                    {
                        "sequence_id": row["sequence_id"],
                        "true_action": row["action"],
                        "response": text,
                    }
                )
        result[condition] = {
            "no_allowed_label": no_allowed,
            "unparseable_json": malformed,
            "missing_or_non_string_label": non_string,
            "off_list_labels": [
                {"label": k, "count": v} for k, v in off_list.most_common()
            ],
            "off_list_by_true_action": [
                {"label": label, "true_action": action, "count": count}
                for (label, action), count in by_action.most_common()
            ],
            "raw_examples": examples,
            "scoring": "diagnostic only; no synonym mapping, answer repair, or alternate accuracy",
        }
    return result


def shared_contract(contract):
    result = {
        k: v
        for k, v in contract.items()
        if k
        not in ("worker", "total_clips", "total_predictions", "code_sha256", "model")
    }
    result["model"] = {k: v for k, v in contract["model"].items() if k != "device_map"}
    result["code_sha256"] = {
        Path(k).name: v for k, v in contract["code_sha256"].items()
    }
    return result


def subject_bootstrap(clips, records):
    """Descriptive paired bootstrap resampling subjects, preserving their clips."""
    index = validate_crop_repeat_coverage(clips, records)
    subjects = sorted({c["subject"] for c in clips})
    totals, deltas = [], []
    for subject in subjects:
        subset = [c for c in clips if c["subject"] == subject]
        totals.append(len(subset))
        deltas.append(
            sum(
                int(index[c["sequence_id"], "cropped_input"]["correct"])
                - int(index[c["sequence_id"], "full"]["correct"])
                for c in subset
            )
        )
    weights = np.random.default_rng(0).multinomial(
        len(subjects), np.ones(len(subjects)) / len(subjects), size=10000
    )
    estimates = (weights @ np.array(deltas)) / (weights @ np.array(totals))
    return {
        "per_subject": [
            {
                "subject": subject,
                "clips": total,
                "net_correct_crop_minus_full": delta,
                "accuracy_difference_crop_minus_full": delta / total,
            }
            for subject, total, delta in zip(subjects, totals, deltas)
        ],
        "subjects": len(subjects),
        "paired_subject_bootstrap_95_ci": np.percentile(
            estimates, [2.5, 97.5]
        ).tolist(),
        "scope": "resample subjects; cameras/sequences within subject retained; descriptive, shared test set across models",
    }


def summarize(args):
    source = json.loads((args.source_root / "source_contract.json").read_text())
    manifest = Path(source["source_manifest"])
    if file_hash(manifest) != source["source_manifest_sha256"]:
        raise ValueError("Original manifest hash changed")
    clips = validate_manifest(json.loads(manifest.read_text()))
    inventory_file = args.source_root / "source_reference/frame_inventory.json"
    if file_hash(inventory_file) != source["inventory_sha256"]:
        raise ValueError("Original frame inventory changed")
    inventory = {r["path"]: r["sha256"] for r in json.loads(inventory_file.read_text())}
    audit_file = args.source_root / "conditions_input_audit.jsonl"
    audit_receipt = json.loads(
        (args.source_root / "conditions_input_audit.json").read_text()
    )
    if audit_receipt["state"] != "complete" or audit_receipt[
        "audit_jsonl_sha256"
    ] != file_hash(audit_file):
        raise ValueError("Independent crop audit receipt/hash differs")
    processor_receipt = json.loads((args.root / "processor_parity.json").read_text())
    if not processor_receipt["all_native_input_tensors_equal_across_models"]:
        raise ValueError("Processor inputs differ across models")
    audit = {
        r["sequence_id"]: r
        for r in map(json.loads, audit_file.read_text().splitlines())
    }
    if set(audit) != {c["sequence_id"] for c in clips}:
        raise ValueError("Independent crop audit incomplete")
    groups = {}
    for name in args.worker:
        directory = args.root / name
        status = json.loads((directory / "status.json").read_text())
        contract = json.loads((directory / "contract.json").read_text())
        if (
            status["state"] != "complete"
            or not contract["fresh_inference"]
            or contract["scope"]
            != "original official-valid NTU60 48/12 cross-subject held-out test"
        ):
            raise ValueError("Require completed fresh official-test inference")
        if (
            contract["conditions"] != list(CONDITIONS)
            or contract["source_manifest_sha256"] != source["source_manifest_sha256"]
            or contract["frame_inventory_sha256"] != source["inventory_sha256"]
            or contract["prompt"] != source["direct_contract"]["prompt"]
        ):
            raise ValueError("Input/condition/Direct contracts changed")
        parity = json.loads((directory / "parity.json").read_text())
        for condition in ("original", "cropped"):
            receipt = parity[condition]
            if (
                not receipt["native_vision_exact"]
                or not receipt["native_generation_exact"]
                or receipt["prefill_logits_max_abs_error"] != 0
            ):
                raise ValueError("Real native inference parity failed")
        for path, digest in contract["code_sha256"].items():
            if file_hash(directory / "code_snapshots" / Path(path).name) != digest:
                raise ValueError("Execution snapshot checksum differs")
        rows = list(
            map(json.loads, (directory / "predictions.jsonl").read_text().splitlines())
        )
        partition = contract["worker"]
        subset = [
            c
            for i, c in enumerate(clips)
            if i % partition["count"] == partition["index"]
        ]
        validate_crop_repeat_coverage(subset, rows)
        if (
            contract["total_clips"] != len(subset)
            or status["completed_clips"] != len(subset)
            or status["predictions"] != len(rows)
        ):
            raise ValueError("Worker completion count differs")
        model = contract["model"]["repo"].split("-")[-1]
        if (
            contract["model"]["revision"] != REVISIONS[model]
            or contract["model_manifest"]["repo"] != contract["model"]["repo"]
            or contract["model_manifest"]["revision"] != contract["model"]["revision"]
        ):
            raise ValueError("Requested pinned model identity differs")
        group = groups.setdefault(
            model,
            {
                "records": [],
                "partitions": set(),
                "shared": shared_contract(contract),
                "receipts": [],
            },
        )
        if (
            group["shared"] != shared_contract(contract)
            or partition["index"] in group["partitions"]
        ):
            raise ValueError("Worker contracts differ or partitions overlap")
        group["partitions"].add(partition["index"])
        group["records"].extend(rows)
        group["receipts"].append(
            {
                "worker": name,
                "partition": partition,
                "contract_sha256": file_hash(directory / "contract.json"),
                "predictions_sha256": file_hash(directory / "predictions.jsonl"),
                "parity_sha256": file_hash(directory / "parity.json"),
            }
        )
    if set(groups) != {"9B", "4B", "2B"}:
        raise ValueError("Require all three requested models")
    summary = {
        "complete": True,
        "clips_per_model": len(clips),
        "conditions": CONDITIONS,
        "models": {},
        "source_manifest_sha256": source["source_manifest_sha256"],
        "frame_inventory_sha256": source["inventory_sha256"],
        "crop_audit_sha256": file_hash(audit_file),
        "processor_parity_sha256": file_hash(args.root / "processor_parity.json"),
        "interpretation": "Greedy fixed-input repeat checks reproducibility, not an independent stochastic replicate. Model-size comparisons share the same test clips.",
    }
    all_records = []
    reference_grids = {}
    common_keys = (
        "input",
        "generation",
        "condition_protocol",
        "prompt",
        "prompt_sha256",
        "torch",
        "transformers",
        "code_sha256",
    )
    for group in groups.values():
        if any(
            group["shared"][key] != groups["9B"]["shared"][key] for key in common_keys
        ):
            raise ValueError(
                "Input, decoding, runtime or execution code differs across models"
            )
    for size in ("9B", "4B", "2B"):
        group = groups[size]
        records = group["records"]
        if group["partitions"] != set(
            range(group["receipts"][0]["partition"]["count"])
        ):
            raise ValueError("Incomplete worker partitions")
        indexed = validate_crop_repeat_coverage(clips, records)
        secondary = []
        for clip in clips:
            full = indexed[clip["sequence_id"], "full"]
            crop = indexed[clip["sequence_id"], "cropped_input"]
            if (
                crop["crop_metadata"] != audit[clip["sequence_id"]]["crop_metadata"]
                or full["crop_metadata"] is not None
                or crop["frame_hashes"] != full["frame_hashes"]
            ):
                raise ValueError("Crop geometry or original hashes changed")
            for row in (full, crop):
                for path, digest in row["frame_hashes"].items():
                    relative = str(
                        Path(path).relative_to(args.source_root / "source_artifacts")
                    )
                    if inventory[relative] != digest:
                        raise ValueError("Frame hash not in original inventory")
                key = row["sequence_id"], row["condition"]
                grid = row["image_grid_thw"]
                if key in reference_grids and reference_grids[key] != grid:
                    raise ValueError("Native image grids differ across model sizes")
                reference_grids[key] = grid
                if (
                    row["token_counts"]["vision_tokens_kept"]
                    != row["token_counts"]["vision_tokens_full"]
                    or row["token_counts"]["mesh_groups_omitted"]
                ):
                    raise ValueError("Full/crop unexpectedly pruned tokens")
                parsed = parse_response(row["response"], source["action_labels"])
                if any(row[k] != v for k, v in parsed.items()) or row["correct"] != (
                    parsed["parsed_label"] == clip["action"]
                ):
                    raise ValueError("Raw response parser/correctness differs")
                label = exact_label_field(row["response"], source["action_labels"])
                secondary.append(
                    {**row, "parsed_label": label, "correct": label == clip["action"]}
                )
        result = crop_repeat_summary(clips, records)
        result["output_label_diagnostics"] = label_diagnostics(records)
        result["subject_cluster"] = subject_bootstrap(clips, records)
        result["secondary_label_field_metric"] = crop_repeat_summary(clips, secondary)
        result["secondary_label_field_metric"]["subject_cluster"] = subject_bootstrap(
            clips, secondary
        )
        result["contract"] = group["shared"]
        result["worker_receipts"] = group["receipts"]
        summary["models"][size] = result
        all_records.extend({**r, "model_size": size} for r in records)
    old_file = args.source_root / "four_conditions_v1/predictions.jsonl"

    old = [
        r
        for r in map(json.loads, old_file.read_text().splitlines())
        if r["condition"] in CONDITIONS
    ]
    previous_index = validate_crop_repeat_coverage(clips, old)
    current_index = validate_crop_repeat_coverage(clips, groups["9B"]["records"])
    for key, row in previous_index.items():
        if row["frame_hashes"] != current_index[key]["frame_hashes"]:
            raise ValueError("Previous/fresh 9B source frames differ")
    for row in old:
        parsed = parse_response(row["response"], source["action_labels"])
        if any(row[k] != v for k, v in parsed.items()) or row["correct"] != (
            parsed["parsed_label"] == row["action"]
        ):
            raise ValueError("Previous responses have inconsistent parsing")
    summary["9B_repeat_vs_previous"] = compare_repeat(
        clips, groups["9B"]["records"], old
    )
    summary["previous_9B_predictions_sha256"] = file_hash(old_file)
    output = args.root / args.run_name
    output.mkdir(exist_ok=True)
    snapshot = output / "code_snapshots"
    snapshot.mkdir(exist_ok=True)
    report_sources = [
        Path(__file__),
        Path("scripts/prepare_qwen_mesh_checkpoint.py"),
        Path("scripts/summarize_ntu_token_drop_full.py"),
        Path("scripts/run_ntu_mesh_token_drop.py"),
        Path("src/motion_understanding/inference/ntu_mesh_crop_repeat_evaluation.py"),
        Path("src/motion_understanding/inference/ntu_mesh_token_drop_evaluation.py"),
    ]
    report_hashes = {}
    for path in report_sources:
        (snapshot / path.name).write_bytes(path.read_bytes())
        report_hashes[path.name] = file_hash(path)
    summary["report_source_sha256"] = report_hashes
    atomic_json(output / "summary.json", summary)
    (output / "predictions.jsonl").write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in sorted(
                all_records,
                key=lambda r: (r["model_size"], r["sequence_id"], r["condition"]),
            )
        )
    )
    atomic_json(
        output / "validation.json",
        {
            "complete": True,
            "models": 3,
            "clips_per_model": len(clips),
            "fresh_predictions": len(all_records),
            "coverage_unique_complete": True,
            "source_frames_and_independent_bboxes_verified": True,
            "native_parity_all_workers": True,
            "all_keep_tokens_verified": True,
            "native_grids_equal_across_models": True,
            "raw_answers_reparsed": True,
            "summary_sha256": file_hash(output / "summary.json"),
            "predictions_sha256": file_hash(output / "predictions.jsonl"),
        },
    )
    render(output, summary)
    print(
        json.dumps(
            {
                s: {
                    k: v["accuracy"]
                    for k, v in summary["models"][s]["conditions"].items()
                }
                for s in summary["models"]
            },
            indent=2,
        )
    )


def render(output, summary):
    sizes = ("9B", "4B", "2B")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, secondary in zip(axes, (False, True)):
        x = np.arange(3)
        for j, (condition, label, color) in enumerate(
            zip(CONDITIONS, ("Full", "Cropped"), ("#3478b8", "#309882"))
        ):
            values = []
            for size in sizes:
                result = summary["models"][size]
                if secondary:
                    result = result["secondary_label_field_metric"]
                values.append(result["conditions"][condition]["accuracy"] * 100)
            bars = ax.bar(x + (j - 0.5) * 0.32, values, 0.32, label=label, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xticks(x, [f"Qwen3.5-{s}" for s in sizes])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accuracy / %")
        ax.set_title(
            "Exact quoted label (secondary)"
            if secondary
            else "Unchanged JSON parser (primary)"
        )
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend()
    fig.suptitle("Fresh full/crop comparison · 3,291 NTU clips per model · BF16 Direct")
    fig.savefig(output / "accuracy.png", dpi=180)
    fig.savefig(output / "accuracy.svg")
    plt.close(fig)
    table = ""
    for size in sizes:
        data = summary["models"][size]
        pair = data["paired"]
        delta = pair["accuracy_difference_crop_minus_full"] * 100
        ci = [v * 100 for v in pair["paired_clip_bootstrap_95_ci"]]
        sci = [
            v * 100 for v in data["subject_cluster"]["paired_subject_bootstrap_95_ci"]
        ]
        table += f"<tr><td>{size}</td><td>{data['conditions']['full']['correct']}/3291 ({data['conditions']['full']['accuracy'] * 100:.2f}%)</td><td>{data['conditions']['cropped_input']['correct']}/3291 ({data['conditions']['cropped_input']['accuracy'] * 100:.2f}%)</td><td>{delta:+.2f} pp</td><td>[{ci[0]:+.2f}, {ci[1]:+.2f}]</td><td>[{sci[0]:+.2f}, {sci[1]:+.2f}]</td><td>{pair['improved']} / {pair['worsened']}</td><td>{pair['mcnemar_exact_two_sided_p']:.3g}</td></tr>"
    adherence = ""
    for size in sizes:
        d = summary["models"][size]["output_label_diagnostics"]
        adherence += f"<tr><td>{size}</td><td>{d['full']['no_allowed_label']}</td><td>{d['cropped_input']['no_allowed_label']}</td><td>{html.escape(json.dumps({c: d[c]['off_list_labels'] for c in CONDITIONS}))}</td></tr>"
    classes = ""
    for i, row in enumerate(summary["models"]["9B"]["per_class"]):
        classes += f"<tr><td>{html.escape(row['action'])}</td><td>{row['total']}</td>"
        for size in sizes:
            r = summary["models"][size]["per_class"][i]
            classes += "".join(
                f"<td>{r[c]['accuracy'] * 100:.2f}%</td>" for c in CONDITIONS
            )
        classes += "</tr>"
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NTU full/crop model-size repeat</title><style>body{{font:16px/1.6 system-ui;color:#223044;max-width:1200px;margin:32px auto;padding:0 16px;background:#f6f8fb}}img{{width:100%}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #dfe4ec}}.scroll{{overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style><h1>Fresh NTU full / crop repeat: Qwen3.5-9B, 4B, 2B</h1><p>All 3,291 original official-valid NTU60 48/12 cross-subject held-out clips. Twelve unchanged chronological images, original Direct prompt, native per-frame resizing (4,096–200,704 pixels), greedy BF16 SDPA inference, thinking disabled, EOS stopping with a 192-token cap. Both conditions are newly inferred for every model; no exclusions, retries, answer repair, or prior-output reuse.</p><img src="accuracy.png" alt="Full and crop accuracy for three model sizes"><div class="scroll"><table><tr><th>Model</th><th>Full JSON accuracy</th><th>Crop JSON accuracy</th><th>Crop − full</th><th>Clip bootstrap 95% CI / pp</th><th>Subject bootstrap 95% CI / pp</th><th>Improved / worsened clips</th><th>McNemar p</th></tr>{table}</table></div><p>The clip bootstrap and McNemar test do not model correlated subjects/cameras. The descriptive subject bootstrap resamples subjects with their clips intact. Three models share the test set; no multiplicity correction is applied. A greedy fixed-input repeat tests reproducibility, not independent random-run evidence.</p><h2>9B repeat vs previous inference</h2><pre>{html.escape(json.dumps(summary["9B_repeat_vs_previous"], indent=2))}</pre><p>Crops use all original nonzero RGB pixels including every person and antialias pixel, tight half-open rectangles with no margin. Original all-black images are preserved (198 frames in 46 clips). Native input grids agree across sizes; full and cropped paths have exact native vision, logit and generation parity on every worker’s real-checkpoint probe.</p><h2>Allowed-label adherence</h2><p>Off-list strings remain incorrect under both established metrics. This raw-string audit does not map synonyms, repair answers or rescore predictions; score changes can reflect label adherence as well as motion recognition.</p><div class="scroll"><table><tr><th>Model</th><th>Full: no allowed label</th><th>Crop: no allowed label</th><th>Raw off-list labels / counts</th></tr>{adherence}</table></div><h2>Per-action primary accuracy</h2><div class="scroll"><table><tr><th>Action</th><th>N</th>{"".join(f"<th>{s} {c}</th>" for s in sizes for c in ("full", "crop"))}</tr>{classes}</table></div><p><a href="summary.json">Complete metrics, parser diagnostics and provenance</a> · <a href="predictions.jsonl">19,746 fresh model responses</a> · <a href="validation.json">Validation receipt</a> · <a href="accuracy.svg">SVG figure</a></p></html>"""
    (output / "report.html").write_text(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--worker", action="append", required=True)
    parser.add_argument("--run-name", default="summary_v1")
    summarize(parser.parse_args())


if __name__ == "__main__":
    main()
