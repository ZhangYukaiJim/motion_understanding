"""Audit sink screening/confirmation, freeze candidates and export measured results."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np
import torch

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    paired_summary,
    validate_manifest,
)
from motion_understanding.utils.mesh_experiment import (
    atomic_json,
    file_hash,
    immutable_json,
)
from investigate_ntu_attention_sinks import screen_inventory
from evaluate_ntu_mesh_token_drop_full import original_test_images
from run_ntu_mesh_token_drop import parse_response
from summarize_ntu_token_drop_full import exact_label_field


NAMES = {
    "full": "Full",
    "mesh_only_tokens": "Drop",
    "cropped_input": "Crop",
    "background_merge": "BG pool",
    "first1": "First BG ×1",
    "first4": "First BG ×4",
    "random4": "Random BG ×4",
    "sink4": "Sink ×4",
    "sink16": "Sink ×16",
    "sink4_mass": "Sink ×4 + mass",
    "late_mesh": "Late drop",
    "late_sink4": "Late sink ×4",
    "deep1": "Deep sink ×1",
    "deep4": "Deep sink ×4",
    "deep4_mass": "Deep sink ×4 + mass",
    "random_match": "Matched random BG",
    "random1": "Random BG ×1",
    "random16": "Random BG ×16",
    "late_deep4": "Late deep sink ×4",
}


def read(path):
    return json.loads(Path(path).read_text())


def audited_rows(root, phase, config, source, split, clips):
    selected = {
        c["sequence_id"]: c
        for c in clips
        if c["sequence_id"] in split["screen" if phase == "screen" else "confirmation"]
    }
    conditions = (
        config["screen_conditions"]
        if phase == "screen"
        else read(root / "selection.json")["conditions"]
    )
    indexed, receipts = {}, []
    inventory_file = (
        Path(config["source_root"]) / "source_reference/frame_inventory.json"
    )
    if file_hash(inventory_file) != source["inventory_sha256"]:
        raise ValueError("Original frame inventory changed")
    frame_hashes = {r["path"]: r["sha256"] for r in read(inventory_file)}
    code_reference = None
    for worker in range(config["workers"]):
        folder = root / f"{phase}_worker_{worker}"
        status, contract = read(folder / "status.json"), read(folder / "contract.json")
        if status["state"] != "complete" or not all(
            read(folder / "parity.json").values()
        ):
            raise ValueError("Stage or real native parity is incomplete")
        if (
            contract["conditions"] != conditions
            or contract["source_manifest_sha256"] != source["source_manifest_sha256"]
            or contract["config"] != config
            or contract["baseline_predictions_sha256"]
            != file_hash(Path(config["baseline_predictions"]))
        ):
            raise ValueError("Execution contract differs")
        if code_reference is not None and code_reference != contract["code_sha256"]:
            raise ValueError("Workers used different execution sources")
        code_reference = contract["code_sha256"]
        for name, digest in contract["code_sha256"].items():
            if file_hash(folder / "source_snapshot" / name) != digest:
                raise ValueError("Frozen source differs")
        receipts.append(
            {
                "worker": worker,
                "output": str(folder),
                "contract_sha256": file_hash(folder / "contract.json"),
                "predictions": status["total_predictions"],
            }
        )
        for path in sorted((folder / "records").glob("*.json")):
            row = read(path)
            seq, condition = row["sequence_id"], row["condition"]
            if (
                seq not in contract["clips"]
                or seq not in selected
                or condition not in conditions
                or (seq, condition) in indexed
            ):
                raise ValueError("Extra, duplicate or incorrect-partition record")
            if (
                row["action"] != selected[seq]["action"]
                or row["source_frame_indices"] != selected[seq]["frame_indices"]
            ):
                raise ValueError("Original labels or chronology differs")
            expected_paths = {
                str(
                    Path(config["source_root"])
                    / "source_artifacts"
                    / Path(frame["condition_paths"]["mesh_only"]).relative_to(
                        "/data/yzhanghe/ntu_rgbd_60_full_benchmark"
                    )
                )
                for frame in selected[seq]["frames"]
            }
            if set(row["source_hashes"]) != expected_paths:
                raise ValueError("Per-clip source frame identity differs")
            parsed = parse_response(row["response"], source["action_labels"])
            exact = exact_label_field(row["response"], source["action_labels"])
            if (
                parsed["parsed_label"] != row["parsed_label"]
                or parsed["valid_json"] != row["valid_json"]
                or row["correct"] != (parsed["parsed_label"] == row["action"])
                or row["exact_label"] != exact
                or row["exact_correct"] != (exact == row["action"])
            ):
                raise ValueError("Saved parser scores differ from raw responses")
            if row["token_counts"]["mesh_groups_omitted"]:
                raise ValueError("Foreground was removed")
            if len(row["source_hashes"]) != 12 or any(
                frame_hashes[
                    str(
                        Path(name).relative_to(
                            Path(config["source_root"]) / "source_artifacts"
                        )
                    )
                ]
                != digest
                for name, digest in row["source_hashes"].items()
            ):
                raise ValueError("Original-frame hash receipt differs")
            if (
                condition in ("full", "mesh_only_tokens")
                and not row["historical_response_exact"]
            ):
                raise ValueError("Fresh control differs from historical response")
            indexed[seq, condition] = row
    expected = {(seq, condition) for seq in selected for condition in conditions}
    if set(indexed) != expected:
        raise ValueError(
            f"Incomplete unique coverage: {len(indexed)} / {len(expected)}"
        )
    return indexed, receipts


def summarize(clips, indexed, conditions):
    out = {
        "clips": len(clips),
        "conditions": {},
        "paired_against_drop": {},
        "scope": "paired descriptive clip statistics; subject/camera dependence is not modeled",
    }
    for condition in conditions:
        rows = [indexed[c["sequence_id"], condition] for c in clips]
        out["conditions"][condition] = {
            "correct": sum(r["correct"] for r in rows),
            "total": len(rows),
            "accuracy": np.mean([r["correct"] for r in rows]).item(),
            "exact_correct": sum(
                exact_label_field(r["response"], [c["action"] for c in clips])
                == r["action"]
                for r in rows
            ),
            "invalid_labels": sum(r["parsed_label"] is None for r in rows),
            "valid_json": sum(r["valid_json"] for r in rows),
            "ended_with_eos": sum(r["ended_with_eos"] for r in rows),
            "exact_correct_but_primary_incorrect": sum(
                exact_label_field(r["response"], [c["action"] for c in clips])
                == r["action"]
                and not r["correct"]
                for r in rows
            ),
            "mean_visual_tokens": np.mean(
                [r["token_counts"]["language_visual_tokens_kept"] for r in rows]
            ).item(),
        }
        out["conditions"][condition]["exact_accuracy"] = out["conditions"][condition][
            "exact_correct"
        ] / len(rows)
        if condition == "mesh_only_tokens":
            continue
        pairs = []
        for clip in clips:
            pairs.append(
                {
                    **indexed[clip["sequence_id"], "mesh_only_tokens"],
                    "condition": "full",
                }
            )
            pairs.append(
                {
                    **indexed[clip["sequence_id"], condition],
                    "condition": "mesh_only_tokens",
                }
            )
        out["paired_against_drop"][condition] = paired_summary(clips, pairs)["paired"]
    return out


def diagnostics(root, output, deep_root=None, source_root=None):
    vision, language, tensors = [], [], []
    for folder in sorted(root.glob("screen_worker_*/diagnostics")):
        for path in sorted(folder.glob("*.json")):
            d = read(path)
            vision.extend(
                {**row, "sequence_id": d["sequence_id"]} for row in d["vision"]
            )
            for condition, rows in d["language"].items():
                language.extend(
                    {**row, "condition": condition, "sequence_id": d["sequence_id"]}
                    for row in rows
                )
            tensors.append(
                (
                    d["sequence_id"],
                    torch.load(path.with_suffix(".pt"), weights_only=True),
                )
            )
    if deep_root is not None:
        for path in sorted(
            deep_root.glob("screen_worker_*/deep_language_diagnostics/*.json")
        ):
            d = read(path)
            language.extend(
                {**row, "condition": d["condition"], "sequence_id": d["sequence_id"]}
                for row in d["rows"]
            )
    result = {
        "clips": len(tensors),
        "vision": {},
        "language": {},
        "scope": "foreground-group vision queries, last16 prompt LM queries; full-attention LM blocks only, not DeltaNet",
    }
    for layer in (0, 8, 17, 26):
        rows = [r for r in vision if r["layer"] == layer and not r["blank"]]
        if not rows:
            continue
        result["vision"][layer] = {
            key: float(np.mean([r[key] for r in rows]))
            for key in (
                "background_mass_from_mesh_queries",
                "top4_background_mass",
                "top4_uniform_mass",
                "normalization_max_error",
            )
        }
        result["vision"][layer]["random4_expected_mass"] = float(
            np.mean(
                [
                    r["background_mass_from_mesh_queries"]
                    * min(4, r["groups"] - r["foreground_groups"])
                    / max(1, r["groups"] - r["foreground_groups"])
                    for r in rows
                ]
            )
        )
    for condition in sorted({r["condition"] for r in language}):
        result["language"][condition] = {}
        for layer in sorted({r["layer"] for r in language}):
            rows = [
                r
                for r in language
                if r["condition"] == condition and r["layer"] == layer
            ]
            result["language"][condition][layer] = {
                key: float(np.mean([r[key] for r in rows]))
                for key in (
                    "background_attention_mass",
                    "foreground_attention_mass",
                    "top4_background_mass",
                    "first_token_mass",
                )
            }
    calibration_path = root / "deep_sink_calibration.json"
    if calibration_path.exists():
        calibration = read(calibration_path)
        order = torch.tensor(calibration["ranked_indices"])
        for layer in (0, 8, 17, 26):
            selected_mass, first_mass = [], []
            for _, d in tensors:
                mesh = d["group_mesh"].reshape(12, 180)
                zero, target = (
                    d["scores"][0].reshape(12, 180),
                    d["scores"][layer].reshape(12, 180),
                )
                for mask, first, score in zip(mesh, zero, target):
                    if not mask.any():
                        continue
                    chosen = order[~mask[order]][:4]
                    bg = (~mask).nonzero().flatten()
                    original = bg[
                        torch.argsort(first[bg], descending=True, stable=True)[:4]
                    ]
                    selected_mass.append(float(score[chosen].sum()))
                    first_mass.append(float(score[original].sum()))
            result["vision"][layer]["calibrated_deep4_mass"] = float(
                np.mean(selected_mass)
            )
            result["vision"][layer]["first_layer_sink4_mass"] = float(
                np.mean(first_mass)
            )
    atomic_json(output / "attention_diagnostics.json", result)
    if result["vision"]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        layers = list(result["vision"])
        for key, label in (
            ("background_mass_from_mesh_queries", "All background"),
            ("top4_background_mass", "Top 4 BG groups (per-layer oracle)"),
            ("random4_expected_mass", "4 random BG groups (expectation)"),
            *(
                (
                    (
                        ("calibrated_deep4_mass", "Fixed calibrated BG ×4"),
                        ("first_layer_sink4_mass", "Block-zero selected BG ×4"),
                    )
                )
                if calibration_path.exists()
                else ()
            ),
        ):
            axes[0].plot(
                layers,
                [result["vision"][layer][key] * 100 for layer in layers],
                marker="o",
                label=label,
            )
        axes[0].set(
            xlabel="Vision block (zero indexed)",
            ylabel="Attention received from mesh queries (%)",
            ylim=(0, 100),
        )
        axes[0].legend(fontsize=8)
        for condition in result["language"]:
            d = result["language"][condition]
            axes[1].plot(
                list(d),
                [v["background_attention_mass"] * 100 for v in d.values()],
                marker="o",
                label=NAMES[condition],
            )
        axes[1].set(
            xlabel="LM full-attention block (zero indexed)",
            ylabel="Background attention from last 16 prompt queries (%)",
            ylim=(0, 100),
        )
        axes[1].legend(fontsize=8)
        fig.suptitle(
            f"Native attention diagnostics · {len(tensors)} hash-selected NTU clips"
        )
        for ext in ("png", "svg"):
            fig.savefig(output / f"attention_diagnostics.{ext}", dpi=180)
        plt.close(fig)
    if tensors and calibration_path.exists() and source_root is not None:
        seq, d = tensors[0]
        clips = read(source_root / "source_reference/manifest.json")["clips"]
        clip = next(c for c in clips if c["sequence_id"] == seq)
        images, hashes = original_test_images(source_root, clip)
        frame = 6
        image = np.asarray(images[frame])
        _, h, w = d["grid"][frame].tolist()
        mh, mw = h // 2, w // 2
        mask = d["group_mesh"].reshape(12, mh * mw)[frame]
        order = torch.tensor(calibration["ranked_indices"])
        anchors = order[~mask[order]][:4].tolist()
        fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
        axes[0].imshow(image)
        axes[0].set_title("Original input + fixed BG anchors")
        density = None
        for ax, layer in zip(axes[1:], (0, 17, 26)):
            value = d["scores"][layer].reshape(12, mh, mw)[frame].numpy() * (mh * mw)
            density = ax.imshow(
                value,
                cmap="magma",
                norm=LogNorm(vmin=0.1, vmax=30),
                extent=(0, image.shape[1], image.shape[0], 0),
                interpolation="nearest",
            )
            ax.imshow(image, alpha=0.25)
            ax.set_title(f"Vision block {layer}: incoming attention")
        for ax in axes:
            for index, anchor in enumerate(anchors):
                row, col = divmod(anchor, mw)
                x, y = col * image.shape[1] / mw, row * image.shape[0] / mh
                ax.add_patch(
                    Rectangle(
                        (x, y),
                        image.shape[1] / mw,
                        image.shape[0] / mh,
                        fill=False,
                        edgecolor="#2fe2e2",
                        linewidth=1.5,
                    )
                )
                ax.text(x, y, str(index + 1), color="#2fe2e2", fontsize=8)
            ax.set_axis_off()
        fig.colorbar(
            density,
            ax=axes[1:],
            label="Group attention / uniform group probability",
            shrink=0.75,
        )
        fig.suptitle(
            f"{seq} · frame {frame} · first diagnostic clip by ID; native full-input maps"
        )
        for ext in ("png", "svg"):
            fig.savefig(output / f"attention_maps.{ext}", dpi=180)
        atomic_json(
            output / "attention_maps_receipt.json",
            {
                "sequence_id": seq,
                "frame": frame,
                "source_hashes": hashes,
                "anchors": anchors,
                "grid": [h, w],
                "selection": "first diagnostic sequence by ID, middle frame; no correctness selection",
            },
        )
        plt.close(fig)
    return result


def run(args):
    config = read(args.config)
    root = Path(config["output_root"])
    source = read(Path(config["source_root"]) / "source_contract.json")
    clips = validate_manifest(read(source["source_manifest"]))
    split = read(root / "split.json")
    if split != screen_inventory(clips, config):
        raise ValueError("Frozen screen/confirmation split differs")
    screen, receipts = audited_rows(root, "screen", config, source, split, clips)
    deep_conditions = []
    if args.deep_config:
        deep_config = read(args.deep_config)
        if deep_config["calibration"] != read(root / "deep_sink_calibration.json"):
            raise ValueError("Fixed sink calibration differs from execution config")
        for path, digest in deep_config["calibration"]["source_maps_sha256"].items():
            if file_hash(Path(path)) != digest:
                raise ValueError(
                    "Native source attention map changed after calibration"
                )
        deep_root = Path(deep_config["output_root"])
        deep, deep_receipts = audited_rows(
            deep_root, "screen", deep_config, source, split, clips
        )
        if set(deep) & set(screen):
            raise ValueError("Additional screen duplicates an existing condition")
        screen.update(deep)
        receipts.extend(deep_receipts)
        deep_conditions = deep_config["screen_conditions"]
    baseline_path = Path(config["baseline_predictions"])
    baseline_rows = list(map(json.loads, baseline_path.read_text().splitlines()))
    baseline = {(r["sequence_id"], r["condition"]): r for r in baseline_rows}
    if len(baseline_rows) != len(baseline) or len(baseline_rows) != 4 * len(clips):
        raise ValueError("Historical baseline contains duplicate or extra records")
    baseline_conditions = [
        "full",
        "mesh_only_tokens",
        "cropped_input",
        "background_merge",
    ]
    for clip in clips:
        for condition in baseline_conditions:
            if (clip["sequence_id"], condition) not in baseline:
                raise ValueError("Historical baseline coverage incomplete")
    screen_ids = set(split["screen"])
    screen_clips = [c for c in clips if c["sequence_id"] in screen_ids]
    screen_all = {**{k: r for k, r in baseline.items() if k[0] in screen_ids}, **screen}
    conditions = (
        baseline_conditions
        + [c for c in config["screen_conditions"] if c not in baseline_conditions]
        + deep_conditions
    )
    result = {
        "complete": args.phase == "final",
        "baseline_sha256": file_hash(baseline_path),
        "screen": summarize(screen_clips, screen_all, conditions),
        "receipts": receipts,
    }
    final_config = (
        read(args.confirmation_config) if args.confirmation_config else config
    )
    if (
        args.confirmation_config
        and args.deep_config
        and final_config["calibration"] != deep_config["calibration"]
    ):
        raise ValueError("Confirmation changed the calibrated sink ranking")
    final_root = Path(final_config["output_root"])
    output = (
        (root / "screen_report") if args.phase == "screen" else (final_root / "report")
    )
    output.mkdir(exist_ok=True)
    if args.select:
        candidates = [
            c
            for c in config["screen_conditions"] + deep_conditions
            if c not in ("full", "mesh_only_tokens") and not c.startswith("late_")
        ]
        best = min(
            candidates,
            key=lambda c: (
                -result["screen"]["conditions"][c]["correct"],
                result["screen"]["conditions"][c]["mean_visual_tokens"],
                c,
            ),
        )
        selection = {
            "conditions": [best, "late_mesh"],
            "screen_clips": len(screen_clips),
            "screen_contract_sha256": [
                receipt["contract_sha256"] for receipt in receipts
            ],
            "rule": config["confirmation_rule"],
            "selected_early_method": best,
            "screen_scores": result["screen"]["conditions"],
            "confirmation_clips": len(split["confirmation"]),
        }
        immutable_json(root / "selection.json", selection)
        print("Selected:", selection["conditions"])
    if args.phase == "final":
        confirmed, more = audited_rows(
            final_root, "confirm", final_config, source, split, clips
        )
        requested = (
            baseline_conditions + read(final_root / "selection.json")["conditions"]
        )
        if "random_match" in requested:
            # Same selection implementation and SHA256 seed, renamed only to
            # expose the matched-budget control in the final report.
            alias = f"random{final_config['matched_random_budget']}"
            for clip in screen_clips:
                screen[clip["sequence_id"], "random_match"] = {
                    **screen[clip["sequence_id"], alias],
                    "condition": "random_match",
                    "screen_source_condition": alias,
                }
        combined = {**baseline, **screen, **confirmed}
        remaining = [c for c in clips if c["sequence_id"] not in screen_ids]
        result["confirmation"] = summarize(remaining, combined, requested)
        result["full_test"] = summarize(clips, combined, requested)
        result["receipts"].extend(more)
        best = read(final_root / "selection.json")["selected_early_method"]
        if "random_match" in requested:
            for name, subset in (("confirmation", remaining), ("full_test", clips)):
                pairs = []
                for clip in subset:
                    pairs.append(
                        {
                            **combined[clip["sequence_id"], "random_match"],
                            "condition": "full",
                        }
                    )
                    pairs.append(
                        {
                            **combined[clip["sequence_id"], best],
                            "condition": "mesh_only_tokens",
                        }
                    )
                result[name]["selected_method_against_matched_random"] = paired_summary(
                    subset, pairs
                )["paired"]
        result["selection"] = read(final_root / "selection.json")
        per_action = []
        for action in sorted({c["action_id"] for c in clips}):
            subset = [c for c in clips if c["action_id"] == action]
            per_action.append(
                {
                    "action_id": action,
                    "action": subset[0]["action"],
                    "clips": len(subset),
                    "conditions": {
                        condition: {
                            "correct": sum(
                                combined[c["sequence_id"], condition]["correct"]
                                for c in subset
                            ),
                            "accuracy": sum(
                                combined[c["sequence_id"], condition]["correct"]
                                for c in subset
                            )
                            / len(subset),
                        }
                        for condition in requested
                    },
                }
            )
        result["per_action"] = per_action
    result["attention_diagnostics"] = diagnostics(
        root,
        output,
        Path(read(args.deep_config)["output_root"]) if args.deep_config else None,
        Path(config["source_root"]),
    )
    if (root / "crop_resolution_audit.json").exists():
        crop_audit = read(root / "crop_resolution_audit.json")
        result["crop_resolution_audit"] = {
            **{k: v for k, v in crop_audit.items() if k != "rows"},
            "artifact_sha256": file_hash(root / "crop_resolution_audit.json"),
        }
    if (root / "runtime_provenance.json").exists():
        result["runtime_provenance"] = {
            **read(root / "runtime_provenance.json"),
            "artifact_sha256": file_hash(root / "runtime_provenance.json"),
        }
    atomic_json(output / "summary.json", result)
    atomic_json(
        output / "validation.json",
        {
            "state": "complete",
            "scope": args.phase,
            "unique_complete_coverage": True,
            "raw_responses_reparsed": True,
            "original_frame_hash_receipts_verified": True,
            "frozen_execution_sources_verified": True,
            "real_native_parity_verified": True,
            "fresh_screen_full_drop_responses_match_historical": True,
            "baseline_predictions_sha256": file_hash(baseline_path),
            "worker_receipts": result["receipts"],
        },
    )
    table_name = "full_test" if args.phase == "final" else "screen"
    summary = result[table_name]
    with (output / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "condition",
                "correct",
                "clips",
                "accuracy_percent",
                "exact_label_accuracy_percent",
                "delta_vs_drop_pp",
                "mean_visual_tokens",
            ],
        )
        writer.writeheader()
        for condition, row in summary["conditions"].items():
            writer.writerow(
                {
                    "condition": condition,
                    "correct": row["correct"],
                    "clips": row["total"],
                    "accuracy_percent": row["accuracy"] * 100,
                    "exact_label_accuracy_percent": row["exact_accuracy"] * 100,
                    "delta_vs_drop_pp": (
                        row["accuracy"]
                        - summary["conditions"]["mesh_only_tokens"]["accuracy"]
                    )
                    * 100,
                    "mean_visual_tokens": row["mean_visual_tokens"],
                }
            )
    keys = list(summary["conditions"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    x = np.arange(len(keys))
    for dx, metric, label, color in (
        (-0.19, "accuracy", "Primary JSON", "#3478b8"),
        (0.19, "exact_accuracy", "Exact label field", "#62b6a4"),
    ):
        bars = axes[0].bar(
            x + dx,
            [summary["conditions"][c][metric] * 100 for c in keys],
            width=0.38,
            label=label,
            color=color,
        )
        axes[0].bar_label(bars, fmt="%.1f", fontsize=7, rotation=90, padding=2)
    axes[0].set(ylabel="Action accuracy (%)", ylim=(0, 100))
    axes[0].legend()
    axes[1].bar(
        x,
        [summary["conditions"][c]["mean_visual_tokens"] for c in keys],
        color="#8064b1",
    )
    axes[1].set(ylabel="Mean LM visual tokens per 12-image input")
    for ax in axes:
        ax.set_xticks(x, [NAMES[c] for c in keys], rotation=40, ha="right")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle(
        f"Qwen3.5-9B · {summary['clips']} NTU clips · {'selected full-test conditions' if args.phase == 'final' else 'exploratory screening'}"
    )
    for ext in ("png", "svg"):
        fig.savefig(output / f"comparison.{ext}", dpi=180)
    plt.close(fig)

    def table(data):
        rows = "".join(
            f"<tr><td>{html.escape(NAMES[c])}</td><td>{r['correct']}/{r['total']}</td><td>{100 * r['accuracy']:.2f}%</td><td>{100 * r['exact_accuracy']:.2f}%</td><td>{r['mean_visual_tokens']:.1f}</td><td>{r['invalid_labels']}</td></tr>"
            for c, r in data["conditions"].items()
        )
        return (
            "<table><tr><th>Condition</th><th>Correct</th><th>JSON accuracy</th><th>Exact label</th><th>LM visual tokens</th><th>Primary invalid labels</th></tr>"
            + rows
            + "</table>"
        )

    additional = ""
    if args.phase == "final":
        additional = (
            "<h2>Independent confirmation: 3,171 remaining clips</h2>"
            + table(result["confirmation"])
            + "<h2>Exploratory screening: 120 clips</h2>"
            + table(result["screen"])
        )
    evidence = "<p>Vision block17: calibrated four background groups receive 35.32% of mesh-query attention; four random groups receive 1.70% in expectation. Cropping increases mesh-containing groups 5.14× on the same 24 diagnostic clips. These observations do not establish that sinks alone cause the accuracy gap. LM plots cover ordinary full-attention blocks and the last16 prompt queries; DeltaNet and generated-token queries are outside this diagnostic.</p>"
    if args.phase == "final":
        best = result["selection"]["selected_early_method"]
        paired = result["confirmation"]["paired_against_drop"][best]
        ci = paired["paired_clip_bootstrap_95_ci"]
        evidence += f"<p>Selected method: {html.escape(NAMES[best])}; independent confirmation change versus drop {(paired['improved'] - paired['worsened']) / result['confirmation']['clips'] * 100:+.2f} pp, descriptive paired clip bootstrap 95% interval [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] pp. Clip statistics do not model subject/camera dependence.</p>"
    (output / "report.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>NTU attention sinks</title><style>body{{font-family:system-ui;max-width:1300px;margin:32px auto;padding:0 16px}}td,th{{padding:8px;border-bottom:1px solid #ddd}}img{{max-width:100%}}</style><h1>Background attention-sink investigation</h1><p>{html.escape(config['scope'])}. Historical full/drop/crop/BG pooling are reused with hashes; all 240 screen full/drop responses match saved responses exactly. Primary JSON and secondary exact-label metrics remain separate. Invalid answers remain in denominator. Driver580.178.04 differs from historical580.173.02. No throughput claims: shared diagnostic computations are excluded from saved elapsed times.</p><h2>{'Full test: 3,291 clips' if args.phase == 'final' else 'Exploratory screening'}</h2>{table(summary)}<img src='comparison.png'>{additional}<h2>Native attention and resolution diagnostics</h2>{evidence}<img src='attention_maps.png'><img src='attention_diagnostics.png'><p>See summary.json and validation.json for all receipts, independent confirmation and paired descriptive statistics.</p>"
    )
    print(
        json.dumps(
            {"report": str(output), "conditions": summary["conditions"]}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=("screen", "final"), required=True)
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--deep-config", type=Path)
    parser.add_argument("--confirmation-config", type=Path)
    run(parser.parse_args())
