"""Audits and paired statistics for the isolated progressive ToMe trial."""

from collections import Counter

from .ntu_mesh_token_drop_evaluation import paired_summary
from .qwen_mesh_token_conditions import CONDITIONS
from .qwen_mesh_tome import conditions


def trial_conditions(config):
    requested = conditions(config["budgets"])
    if config.get("include_background_merge", False):
        return (*CONDITIONS, *(c for c in requested if c.startswith("tome_r")))
    return requested


def accuracy_conditions(config):
    requested = trial_conditions(config)
    if config.get("fresh_baseline_accuracy", False):
        return requested
    return tuple(c for c in requested if c.startswith("tome_r"))


def performance_conditions(config):
    requested = trial_conditions(config)
    if config.get("tome_only_performance", False):
        if config.get("placement") != "two_gpu" or not config.get(
            "historical_performance_root"
        ):
            raise ValueError("ToMe-only performance requires its two-GPU reference")
        return tuple(c for c in requested if c.startswith("tome_r"))
    return requested


def validate_historical_performance_contract(previous, current):
    for key in ("input", "prompt_sha256", "torch", "transformers"):
        if previous[key] != current[key]:
            raise ValueError(f"Historical performance differs in {key}")
    for key in ("repo", "revision", "dtype"):
        if previous["model"][key] != current["model"][key]:
            raise ValueError(f"Historical model differs in {key}")
    maps = [
        {k: str(v) for k, v in c["model"]["device_map"].items()}
        for c in (previous, current)
    ]
    if maps[0] != maps[1] or set(maps[1].values()) != {"0", "1"}:
        raise ValueError("Historical two-GPU model placement differs")
    for key, old in (("warmups", "warmups"), ("repeats", "measured_repeats")):
        if (
            current["performance"][key]
            != previous["protocol"][f"{old}_per_clip_condition_mode"]
        ):
            raise ValueError("Historical performance repeat settings differ")
    if previous["new_condition_protocol"] != current["baseline_protocol"]:
        raise ValueError("Historical baseline condition protocol differs")
    if current["gpu_indices"] != [0, 1] or current["performance"]["modes"] != [
        "fixed_64",
        "direct_eos",
    ]:
        raise ValueError("Historical performance placement or output modes differ")
    if any(value != "None" for value in previous["backend"].values()) or any(
        current["backend_fast_kernels"].values()
    ):
        raise ValueError("Historical fallback DeltaNet backend differs")


def historical_performance_records(records, warmups):
    """Normalize legacy repeat indices for auditing; never rewrite source rows."""
    return [
        {
            **r,
            "repeat": r["repeat"] + warmups
            if r["kind"] == "warmup"
            else (0 if r["kind"] == "flops" else r["repeat"]),
        }
        for r in records
    ]


def validate_tome_counts(counts, *, r, depth):
    raw = counts["frame_vision_tokens_full"]
    if r < 0 or any(n < 4 or n % 4 for n in raw):
        raise ValueError("Invalid native group inventory")
    groups = [n // 4 for n in raw]
    layers = []
    for _ in range(depth):
        groups = [n - min(r, n // 2) for n in groups]
        layers.append(groups)
    if counts["tome_r"] != r or counts["frame_groups_after_each_layer"] != layers:
        raise ValueError("Executed ToMe schedule differs from configured budget")
    if (
        counts["vision_token_mass"] != sum(raw)
        or counts["frame_group_mass"] != [n // 4 for n in raw]
        or not counts["source_groups_conserved"]
    ):
        raise ValueError("ToMe source mass was lost")
    for full, final, assignment, anchors, masses in zip(
        raw,
        groups,
        counts["frame_source_assignment"],
        counts["frame_final_anchors"],
        counts["frame_final_group_masses"],
        strict=True,
    ):
        if (
            len(assignment) != full // 4
            or set(assignment) != set(range(final))
            or len(anchors) != final
            or anchors != sorted(set(anchors))
            or any(a < 0 or a >= full // 4 for a in anchors)
        ):
            raise ValueError("Invalid frame-local source assignment or anchors")
        if any(assignment[anchor] != i for i, anchor in enumerate(anchors)):
            raise ValueError("Destination anchor is not a member of its merged token")
        inventory = Counter(assignment)
        if masses != [inventory[i] for i in range(final)]:
            raise ValueError("Source membership and group masses disagree")
    kept = [n * 4 for n in groups]
    if (
        counts["frame_vision_tokens_kept"] != kept
        or counts["vision_tokens_full"] != sum(raw)
        or counts["vision_tokens_kept"] != sum(kept)
        or counts["language_visual_tokens_full"] != sum(raw) // 4
        or counts["language_visual_tokens_kept"] != sum(groups)
    ):
        raise ValueError("Final ToMe token inventory differs")


def validate_coverage(clips, records, conditions):
    wanted = {(c["sequence_id"], condition) for c in clips for condition in conditions}
    indexed = {(r["sequence_id"], r["condition"]): r for r in records}
    if len(indexed) != len(records) or set(indexed) != wanted:
        raise ValueError("Require unique complete original clip/condition coverage")
    for clip in clips:
        for condition in conditions:
            row = indexed[clip["sequence_id"], condition]
            if (
                row["action"] != clip["action"]
                or row["source_frame_indices"] != clip["frame_indices"]
            ):
                raise ValueError("Original label or sampled frames changed")
    return indexed


def accuracy_summary(clips, records, conditions):
    indexed = validate_coverage(clips, records, conditions)
    summary = {
        "complete": True,
        "clips": len(clips),
        "conditions": {},
        "paired_against_full": {},
        "per_class": [],
    }
    for condition in conditions[1:]:
        pairs = [
            row
            for c in clips
            for row in (
                indexed[c["sequence_id"], "full"],
                {
                    **indexed[c["sequence_id"], condition],
                    "condition": "mesh_only_tokens",
                },
            )
        ]
        paired = paired_summary(clips, pairs)
        summary["conditions"]["full"] = paired["conditions"]["full"]
        summary["conditions"][condition] = paired["conditions"]["mesh_only_tokens"]
        comparison = dict(paired["paired"])
        comparison["accuracy_difference_condition_minus_full"] = comparison.pop(
            "accuracy_difference_drop_minus_full"
        )
        summary["paired_against_full"][condition] = comparison
    for action_id in sorted({c["action_id"] for c in clips}):
        subset = [c for c in clips if c["action_id"] == action_id]
        row = {
            "action_id": action_id,
            "action": subset[0]["action"],
            "total": len(subset),
        }
        for condition in conditions:
            correct = sum(
                indexed[c["sequence_id"], condition]["correct"] for c in subset
            )
            row[condition] = {"correct": correct, "accuracy": correct / len(subset)}
        summary["per_class"].append(row)
    return summary


def audit_performance(records, clip_ids, conditions, warmups, repeats, modes):
    expected = Counter(
        (clip, condition, mode, kind, repeat)
        for clip in clip_ids
        for condition in conditions
        for mode in modes
        for kind, count in (("warmup", warmups), ("measured", repeats), ("flops", 1))
        for repeat in range(count)
    )
    actual = Counter(
        (r["sequence_id"], r["condition"], r["mode"], r["kind"], r["repeat"])
        for r in records
    )
    if actual != expected:
        raise ValueError(
            "Performance warmup/measured/profile coverage is incomplete or duplicated"
        )
    ids = {}
    for row in records:
        key = (row["sequence_id"], row["condition"], row["mode"])
        if ids.setdefault(key, row["generated_ids"]) != row["generated_ids"]:
            raise ValueError("Repeated or profiled generated IDs differ")
        if row["mode"] == "fixed_64" and (
            row["generated_tokens"] != 64 or row["cached_decode_steps"] != 63
        ):
            raise ValueError("Fixed decode workload differs")
        if row["profiled"] != (row["kind"] == "flops"):
            raise ValueError("Timing was mixed with FLOP profiling")
