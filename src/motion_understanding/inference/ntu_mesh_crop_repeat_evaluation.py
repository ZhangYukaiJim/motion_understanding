"""Strict paired full/crop accounting and deterministic-repeat comparisons."""

from __future__ import annotations

from .ntu_mesh_token_drop_evaluation import paired_summary

CONDITIONS = ("full", "cropped_input")


def validate_crop_repeat_coverage(clips, records):
    expected = {(c["sequence_id"], k) for c in clips for k in CONDITIONS}
    indexed = {(r["sequence_id"], r["condition"]): r for r in records}
    if len(indexed) != len(records) or set(indexed) != expected:
        raise ValueError("Require exactly one fresh full/crop record per original clip")
    for clip in clips:
        for condition in CONDITIONS:
            row = indexed[clip["sequence_id"], condition]
            if (
                row["action"] != clip["action"]
                or row["source_frame_indices"] != clip["frame_indices"]
            ):
                raise ValueError("Original labels or frame sampling changed")
    return indexed


def crop_repeat_summary(clips, records):
    validate_crop_repeat_coverage(clips, records)
    remapped = [
        {
            **r,
            "condition": "mesh_only_tokens"
            if r["condition"] == "cropped_input"
            else "full",
        }
        for r in records
    ]
    result = paired_summary(clips, remapped)
    result["conditions"]["cropped_input"] = result["conditions"].pop("mesh_only_tokens")
    result["paired"]["accuracy_difference_crop_minus_full"] = result["paired"].pop(
        "accuracy_difference_drop_minus_full"
    )
    for row in result["per_class"]:
        row["cropped_input"] = row.pop("mesh_only_tokens")
    for row in result["label_changes"]:
        row["crop"] = row.pop("drop")
        row["crop_correct"] = row.pop("drop_correct")
    return result


def compare_repeat(clips, fresh, previous):
    current = validate_crop_repeat_coverage(clips, fresh)
    old = validate_crop_repeat_coverage(clips, previous)
    result = {}
    for condition in CONDITIONS:
        pairs = [
            (old[c["sequence_id"], condition], current[c["sequence_id"], condition])
            for c in clips
        ]
        differences = [
            a["sequence_id"] for a, b in pairs if a["response"] != b["response"]
        ]
        id_pairs = [
            (a, b) for a, b in pairs if "generated_ids" in a and "generated_ids" in b
        ]
        result[condition] = {
            "total": len(clips),
            "exact_response_matches": sum(
                a["response"] == b["response"] for a, b in pairs
            ),
            "previous_generated_ids_available": len(id_pairs),
            "exact_generated_id_matches": sum(
                a["generated_ids"] == b["generated_ids"] for a, b in id_pairs
            )
            if id_pairs
            else None,
            "parsed_label_matches": sum(
                a["parsed_label"] == b["parsed_label"] for a, b in pairs
            ),
            "correctness_matches": sum(a["correct"] == b["correct"] for a, b in pairs),
            "previous_correct": sum(a["correct"] for a, _ in pairs),
            "fresh_correct": sum(b["correct"] for _, b in pairs),
            "response_difference_clips": differences,
        }
    return result
