"""Run and audit fixed Deep8/16/32 budgets without reselecting the sink ranking."""

from __future__ import annotations

import argparse
import csv
import fcntl
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from investigate_ntu_attention_sinks import read, screen_inventory
from queue_ntu_attention_sinks import schedule
from summarize_ntu_attention_sinks import audited_rows, summarize
from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    paired_summary,
    validate_manifest,
)
from motion_understanding.utils.mesh_experiment import (
    atomic_json,
    file_hash,
    immutable_json,
)


REFERENCES = [
    "full",
    "mesh_only_tokens",
    "cropped_input",
    "background_merge",
    "deep4",
    "random_match",
]
NAMES = {
    "full": "Full",
    "mesh_only_tokens": "Drop",
    "cropped_input": "Crop",
    "background_merge": "BG pool",
    "deep4": "Deep4",
    "random_match": "Random4",
    "deep8": "Deep8",
    "deep16": "Deep16",
    "deep32": "Deep32",
}


def verify_pin(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Historical artifact changed: {path}")


def load_references(spec):
    """Recheck immutable source snapshots and complete historical predictions."""
    prior = Path(spec["prior_root"])
    final = prior / "confirmation_focused_v1"
    for name, key in (
        ("summary.json", "prior_summary_sha256"),
        ("validation.json", "prior_validation_sha256"),
    ):
        verify_pin(final / "report" / name, spec[key])
    validation = read(final / "report/validation.json")
    if validation["state"] != "complete" or not all(
        validation[k]
        for k in (
            "unique_complete_coverage",
            "raw_responses_reparsed",
            "original_frame_hash_receipts_verified",
            "frozen_execution_sources_verified",
            "real_native_parity_verified",
            "fresh_screen_full_drop_responses_match_historical",
        )
    ):
        raise ValueError("Historical final validation is incomplete")
    base = read(prior / "screen_worker_0/contract.json")["config"]
    verify_pin(Path(base["baseline_predictions"]), spec["baseline_predictions_sha256"])
    source = read(Path(base["source_root"]) / "source_contract.json")
    verify_pin(Path(source["source_manifest"]), source["source_manifest_sha256"])
    clips = validate_manifest(read(source["source_manifest"]))
    split = read(prior / "split.json")
    if split != screen_inventory(clips, base):
        raise ValueError("Historical split changed")
    calibration_path = prior / "deep_sink_calibration.json"
    verify_pin(calibration_path, spec["calibration_sha256"])
    calibration = read(calibration_path)
    for name, digest in calibration["source_maps_sha256"].items():
        verify_pin(Path(name), digest)
    deep_config = read(prior / "deep_sink_extension/config.json")
    final_config = read(final / "config.json")
    if (
        deep_config["calibration"] != calibration
        or final_config["calibration"] != calibration
    ):
        raise ValueError("Historical calibration contracts differ")
    receipts = []
    for folder, phase, config in (
        (prior, "screen", base),
        (prior / "deep_sink_extension", "screen", deep_config),
        (final, "confirm", final_config),
    ):
        rows, stage_receipts = audited_rows(folder, phase, config, source, split, clips)
        receipts.extend(stage_receipts)
        if folder == prior:
            controls = rows
        elif phase == "screen":
            deep_screen = rows
        else:
            confirmed = rows
    raw = [
        json.loads(line)
        for line in Path(base["baseline_predictions"]).read_text().splitlines()
    ]
    indexed = {(r["sequence_id"], r["condition"]): r for r in raw}
    expected = {(c["sequence_id"], k) for c in clips for k in REFERENCES[:4]}
    if len(raw) != len(indexed) or set(indexed) != expected:
        raise ValueError("Historical baseline coverage differs")
    for key, row in controls.items():
        if (
            key[1] in ("full", "mesh_only_tokens")
            and row["response"] != indexed[key]["response"]
        ):
            raise ValueError("Historical fresh full/drop controls differ")
    for clip in clips:
        seq = clip["sequence_id"]
        for condition in ("deep4", "random_match"):
            if seq in split["screen"]:
                alias = "random4" if condition == "random_match" else condition
                record = deep_screen.get((seq, alias), controls.get((seq, alias)))
                indexed[seq, condition] = {**record, "condition": condition}
            else:
                indexed[seq, condition] = confirmed[seq, condition]
    return base, source, clips, split, calibration, indexed, receipts


def prepare(spec_path):
    spec = read(spec_path)
    base, source, clips, split, calibration, references, receipts = load_references(
        spec
    )
    root = Path(spec["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    immutable_json(root / "request.json", spec)
    immutable_json(root / "split.json", split)
    runtime = read(Path(spec["prior_root"]) / "runtime_provenance.json")
    import transformers
    from transformers.models.qwen3_5 import modeling_qwen3_5

    current = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "backend_source_sha256": file_hash(Path(modeling_qwen3_5.__file__)),
    }
    if any(current[k] != runtime[k] for k in current):
        raise ValueError("Runtime differs from the completed sink investigation")
    immutable_json(root / "runtime_provenance.json", current)
    config = {
        **base,
        "output_root": str(root),
        "workers": spec["workers"],
        "screen_conditions": spec["screen_controls"] + spec["conditions"],
        "calibration": calibration,
        "scope": spec["scope"],
        "confirmation_rule": "All three user-requested budgets are fixed in advance; no winner selection",
        "extra_source_files": [
            str(Path(__file__).relative_to(Path.cwd())),
            str(spec_path),
            "scripts/summarize_ntu_attention_sinks.py",
        ],
    }
    execution = root / "config.json"
    immutable_json(execution, config)
    immutable_json(
        root / "selection.json",
        {
            "conditions": spec["conditions"],
            "rule": config["confirmation_rule"],
            "calibration_sha256": spec["calibration_sha256"],
        },
    )
    immutable_json(
        root / "reference_receipts.json",
        {
            "workers": receipts,
            "baseline_sha256": spec["baseline_predictions_sha256"],
            "prior_summary_sha256": spec["prior_summary_sha256"],
            "prior_validation_sha256": spec["prior_validation_sha256"],
        },
    )
    return spec, config, execution, source, clips, split, references


def audit_anchor_budgets(rows, references, calibration):
    """Audit actual per-frame selections and counts against historical foreground."""
    ranking, n = calibration["ranked_indices"], calibration["groups_per_frame"]
    for (seq, condition), row in rows.items():
        if not condition.startswith("deep"):
            continue
        budget = int(condition[4:])
        base = references[seq, "mesh_only_tokens"]["token_counts"]
        expected_total = base["language_visual_tokens_kept"]
        if len(row["anchors"]) != 12:
            raise ValueError("Background anchor frame inventory differs")
        for frame, anchor in enumerate(row["anchors"]):
            bg = anchor["background_total"]
            chosen = anchor["retained_background_indices"]
            k = min(budget, bg)
            if (
                anchor["frame"] != frame
                or len(chosen) != k
                or len(set(chosen)) != k
                or sorted(chosen) != chosen
                or any(i < 0 or i >= n for i in chosen)
                or bg != n - base["frame_vision_tokens_kept"][frame] // 4
                or row["token_counts"]["frame_vision_tokens_kept"][frame]
                != base["frame_vision_tokens_kept"][frame] + 4 * k
            ):
                raise ValueError("Background budget or foreground count differs")
            # Deep4 is an exact frozen-ranking prefix control where available.
            if budget >= 4:
                old = references[seq, "deep4"]["anchors"][frame][
                    "retained_background_indices"
                ]
                if not set(old) <= set(chosen):
                    raise ValueError("Larger budget omitted a historical Deep4 anchor")
            if not set(chosen) <= set(ranking):
                raise ValueError("Anchor outside frozen ranking")
            for smaller in (4, 8, 16):
                if smaller >= budget or (seq, f"deep{smaller}") not in rows:
                    continue
                previous = rows[seq, f"deep{smaller}"]["anchors"][frame]
                if not set(previous["retained_background_indices"]) <= set(chosen):
                    raise ValueError("Deep background budgets are not nested")
            expected_total += k
        if row["token_counts"]["language_visual_tokens_kept"] != expected_total:
            raise ValueError("Visual token count differs from anchor budget")


def report(spec, config, source, clips, split, references, *, final):
    root = Path(spec["output_root"])
    screen, receipts = audited_rows(root, "screen", config, source, split, clips)
    for (seq, condition), row in screen.items():
        if condition in spec["screen_controls"]:
            old = references[seq, condition]
            if row["response"] != old["response"]:
                raise ValueError(f"Fresh control differs: {seq} {condition}")
            if condition == "deep4" and (
                row["anchors"] != old["anchors"]
                or row["generated_ids"] != old["generated_ids"]
            ):
                raise ValueError("Deep4 anchor or generated-ID parity failed")
    audit_anchor_budgets(screen, references, config["calibration"])
    fresh = dict(screen)
    if final:
        confirmed, more = audited_rows(root, "confirm", config, source, split, clips)
        if set(confirmed) & set(fresh):
            raise ValueError("Screen and confirmation overlap")
        audit_anchor_budgets(confirmed, references, config["calibration"])
        fresh.update(confirmed)
        receipts.extend(more)
    conditions = REFERENCES + spec["conditions"]
    combined = {**references, **fresh}
    screen_clips = [c for c in clips if c["sequence_id"] in split["screen"]]
    result = {
        "complete": final,
        "scope": spec["scope"],
        "screen": summarize(screen_clips, combined, conditions),
        "receipts": receipts,
        "reference_receipts": read(root / "reference_receipts.json"),
        "calibration_sha256": spec["calibration_sha256"],
    }
    if final:
        remaining = [c for c in clips if c["sequence_id"] in split["confirmation"]]
        result["full_test"] = summarize(clips, combined, conditions)
        result["confirmation"] = summarize(remaining, combined, conditions)
        for key, subset in (("full_test", clips), ("confirmation", remaining)):
            result[key]["paired_against_deep4"] = {}
            for condition in spec["conditions"]:
                pairs = [
                    dict(combined[c["sequence_id"], k], condition=alias)
                    for c in subset
                    for k, alias in (("deep4", "full"), (condition, "mesh_only_tokens"))
                ]
                result[key]["paired_against_deep4"][condition] = paired_summary(
                    subset, pairs
                )["paired"]
        result["per_action"] = [
            {"action": subset[0]["action"], **summarize(subset, combined, conditions)}
            for action in sorted({c["action_id"] for c in clips})
            if (subset := [c for c in clips if c["action_id"] == action])
        ]
    output = root / ("report" if final else "screen_report")
    output.mkdir(exist_ok=True)
    atomic_json(output / "summary.json", result)
    atomic_json(
        output / "validation.json",
        {
            "state": "complete",
            "scope": "full_test" if final else "screen",
            "unique_complete_coverage": True,
            "raw_responses_reparsed": True,
            "frame_hashes_and_frozen_sources_verified": True,
            "real_native_parity_verified": True,
            "fresh_full_drop_controls_exact": True,
            "fresh_deep4_responses_ids_and_anchors_exact": True,
            "per_frame_background_budgets_verified": True,
            "worker_receipts": receipts,
        },
    )
    summary = result["full_test" if final else "screen"]
    base_accuracy = summary["conditions"]["mesh_only_tokens"]["accuracy"]
    with (output / "comparison.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "condition",
                "correct",
                "clips",
                "json_accuracy_percent",
                "exact_label_accuracy_percent",
                "delta_vs_drop_pp",
                "mean_visual_tokens",
            ]
        )
        for name, row in summary["conditions"].items():
            writer.writerow(
                [
                    name,
                    row["correct"],
                    row["total"],
                    100 * row["accuracy"],
                    100 * row["exact_accuracy"],
                    100 * (row["accuracy"] - base_accuracy),
                    row["mean_visual_tokens"],
                ]
            )
    plot_budgets = [0, 4, 8, 16, 32]
    plotted = ["mesh_only_tokens", "deep4", *spec["conditions"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for metric, label, style in (
        ("accuracy", "Primary JSON", "o-"),
        ("exact_accuracy", "Exact label field", "s--"),
    ):
        axes[0].plot(
            plot_budgets,
            [100 * summary["conditions"][c][metric] for c in plotted],
            style,
            label=label,
        )
    for name, color in (("full", "gray"), ("cropped_input", "green")):
        axes[0].axhline(
            100 * summary["conditions"][name]["accuracy"],
            ls=":",
            color=color,
            label=f"{NAMES[name]} primary",
        )
    axes[0].set(
        xlabel="Retained background groups per frame",
        ylabel="Action accuracy (%)",
        xticks=plot_budgets,
    )
    axes[0].legend(fontsize=8)
    axes[1].plot(
        plot_budgets,
        [summary["conditions"][c]["mean_visual_tokens"] for c in plotted],
        "o-",
    )
    axes[1].set(
        xlabel="Retained background groups per frame",
        ylabel="Mean LM visual tokens per clip",
        xticks=plot_budgets,
    )
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(
        f"Qwen3.5-9B · {summary['clips']} NTU clips · fixed Deep background budgets"
    )
    for suffix in ("png", "svg"):
        fig.savefig(output / f"comparison.{suffix}", dpi=180)
    plt.close(fig)
    rows = "".join(
        f"<tr><td>{html.escape(NAMES[name])}</td><td>{100 * r['accuracy']:.2f}%</td>"
        f"<td>{100 * r['exact_accuracy']:.2f}%</td><td>{r['mean_visual_tokens']:.2f}</td></tr>"
        for name, r in summary["conditions"].items()
    )
    (output / "report.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Deep background budgets</title>"
        "<style>body{font-family:system-ui;max-width:1200px;margin:32px auto}td,th{padding:8px}img{max-width:100%}</style>"
        f"<h1>Deep8 / Deep16 / Deep32 · {'full test' if final else '120-clip diagnostic'}</h1>"
        f"<p>{html.escape(spec['scope'])}</p><p>Historical references are reused with hashes and complete coverage; "
        "fresh screen full/drop responses and Deep4 responses/IDs/anchors match exactly. Driver580.178.04 differs "
        "from the original baseline580.173.02. Independent remaining-clip comparisons and paired descriptive "
        "statistics are in summary.json; subject/camera dependence is not modeled. These larger budgets lack "
        "matched random controls and cannot isolate sink specificity from token count. No throughput/FLOP/memory measurement.</p>"
        "<table><tr><th>Condition</th><th>JSON accuracy</th><th>Exact label</th><th>Visual tokens</th></tr>"
        f"{rows}</table><img src='comparison.png'><p><a href='comparison.csv'>CSV</a> · "
        "<a href='summary.json'>Summary</a> · <a href='validation.json'>Audit</a></p>"
    )
    print(
        json.dumps(
            {
                "stage": "final" if final else "screen",
                "report": str(output),
                "conditions": summary["conditions"],
            }
        ),
        flush=True,
    )


def main(args):
    root = Path(read(args.config)["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            spec, config, execution, source, clips, split, references = prepare(
                args.config
            )
            if args.report_only:
                report(spec, config, source, clips, split, references, final=True)
                return
            schedule(execution, "screen", root, "screening_fixed_budgets")
            report(spec, config, source, clips, split, references, final=False)
            schedule(execution, "confirm", root, "full_accuracy_fixed_budgets")
            report(spec, config, source, clips, split, references, final=True)
            atomic_json(
                root / "queue_status.json",
                {"state": "complete", "report": str(root / "report/report.html")},
            )
        except Exception as exc:
            atomic_json(
                root / "queue_status.json", {"state": "failed", "error": str(exc)}
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true")
    main(parser.parse_args())
