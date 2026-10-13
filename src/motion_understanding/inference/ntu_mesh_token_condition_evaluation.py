"""Four-condition inventory validation and paired accuracy summaries."""

from __future__ import annotations

from .ntu_mesh_token_drop_evaluation import paired_summary
from .qwen_mesh_token_conditions import CONDITIONS


def validate_condition_coverage(clips, records):
    wanted = {(c["sequence_id"], condition) for c in clips for condition in CONDITIONS}
    indexed = {(r["sequence_id"], r["condition"]): r for r in records}
    if len(indexed) != len(records) or set(indexed) != wanted:
        raise ValueError(
            "Require exactly one record for every original clip and all four conditions"
        )
    for clip in clips:
        for condition in CONDITIONS:
            record = indexed[clip["sequence_id"], condition]
            if (
                record["action"] != clip["action"]
                or record["source_frame_indices"] != clip["frame_indices"]
            ):
                raise ValueError("Original labels or frame sampling changed")
    return indexed


def four_condition_summary(clips, records):
    indexed = validate_condition_coverage(clips, records)
    summary = {
        "complete": True,
        "clips": len(clips),
        "conditions": {},
        "paired_against_full": {},
        "per_class": [],
    }
    for condition in CONDITIONS[1:]:
        # Reuse the established bootstrap/McNemar accounting without modifying
        # the historical two-condition evaluator or any original predictions.
        pairs = []
        for clip in clips:
            pairs.append(indexed[clip["sequence_id"], "full"])
            pairs.append(
                {
                    **indexed[clip["sequence_id"], condition],
                    "condition": "mesh_only_tokens",
                }
            )
        pair_summary = paired_summary(clips, pairs)
        summary["conditions"]["full"] = pair_summary["conditions"]["full"]
        summary["conditions"][condition] = pair_summary["conditions"][
            "mesh_only_tokens"
        ]
        paired = dict(pair_summary["paired"])
        paired["accuracy_difference_condition_minus_full"] = paired.pop(
            "accuracy_difference_drop_minus_full"
        )
        summary["paired_against_full"][condition] = paired
    for action_id in sorted({c["action_id"] for c in clips}):
        subset = [c for c in clips if c["action_id"] == action_id]
        item = {
            "action_id": action_id,
            "action": subset[0]["action"],
            "total": len(subset),
        }
        for condition in CONDITIONS:
            correct = sum(
                indexed[c["sequence_id"], condition]["correct"] for c in subset
            )
            item[condition] = {"correct": correct, "accuracy": correct / len(subset)}
        summary["per_class"].append(item)
    return summary
