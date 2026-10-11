"""Official Direct split checks and paired full/drop accuracy accounting."""

from __future__ import annotations

from collections import Counter
import math

import numpy as np

from .qwen_mesh_token_drop import MeshTokenSelection, select_mesh_groups


HELD_OUT_ACTIONS = (4, 6, 10, 13, 16, 41, 43, 48, 52, 57, 59, 60)
TRAIN_SUBJECTS = frozenset(
    {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38}
)


def select_test_mesh_groups(pixels, grid, *, drop=True, **kwargs):
    """Official test permits black frames; remove their entire visual segment.

    Keep the original frame start/end text markers and M-RoPE coordinates via
    build_selected_language_input. Never insert background anchor tokens or
    exclude affected clips. The five-clip selector keeps its stricter contract.
    """
    dense = select_mesh_groups(pixels, grid, drop=False, **kwargs)
    if not drop:
        return dense
    groups = dense.group_mesh
    patches = groups.repeat_interleave(kwargs.get("merge", 2) ** 2)
    lengths = [int(segment.sum()) for segment in patches.split(dense.raw_lengths)]
    if not groups.any():
        raise ValueError("The original test inventory has no entirely black clips")
    return MeshTokenSelection(patches, groups, dense.raw_lengths, lengths, groups)


def validate_manifest(manifest, *, expected_clips=3291):
    if (
        manifest["split"] != "ntu60_48_cs"
        or manifest["protocol_split"] != "test"
        or tuple(manifest["action_ids"]) != HELD_OUT_ACTIONS
    ):
        raise ValueError(
            "Require the original NTU60 48/12 cross-subject held-out test split"
        )
    clips = manifest["clips"]
    if len(clips) != expected_clips or len({c["sequence_id"] for c in clips}) != len(
        clips
    ):
        raise ValueError("Unexpected or duplicate clip inventory")
    for clip in clips:
        if (
            clip["action_id"] not in HELD_OUT_ACTIONS
            or clip["subject"] in TRAIN_SUBJECTS
            or clip["split"] != "test"
        ):
            raise ValueError(
                f"Clip violates the held-out cross-subject split: {clip['sequence_id']}"
            )
        if len(clip["frames"]) != 12 or len(clip["frame_indices"]) != 12:
            raise ValueError("Direct requires the twelve original sampled frames")
        if clip["frame_indices"] != sorted(clip["frame_indices"]):
            raise ValueError("Original frame chronology must be preserved")
    return clips


def paired_summary(clips, records):
    """Invalid answers remain in the denominator; reject missing or extra pairs."""
    indexed = {(r["sequence_id"], r["condition"]): r for r in records}
    wanted = {
        (c["sequence_id"], condition)
        for c in clips
        for condition in ("full", "mesh_only_tokens")
    }
    if len(indexed) != len(records) or set(indexed) != wanted:
        raise ValueError(
            "Accuracy requires exactly one full/drop record for every test clip"
        )
    conditions = {}
    per_class = []
    for condition in ("full", "mesh_only_tokens"):
        rows = [indexed[c["sequence_id"], condition] for c in clips]
        correct = sum(r["correct"] for r in rows)
        conditions[condition] = {
            "correct": correct,
            "total": len(rows),
            "accuracy": correct / len(rows),
            "invalid_labels": sum(r["parsed_label"] is None for r in rows),
            "valid_json": sum(r["valid_json"] for r in rows),
            "ended_with_eos": sum(r["ended_with_eos"] for r in rows),
            "visual_tokens": sum(
                r["token_counts"]["language_visual_tokens_kept"] for r in rows
            ),
        }
    transitions = Counter()
    changes = []
    for clip in clips:
        full = indexed[clip["sequence_id"], "full"]
        drop = indexed[clip["sequence_id"], "mesh_only_tokens"]
        transitions[bool(full["correct"]), bool(drop["correct"])] += 1
        if full["parsed_label"] != drop["parsed_label"]:
            changes.append(
                {
                    "sequence_id": clip["sequence_id"],
                    "action": clip["action"],
                    "full": full["parsed_label"],
                    "drop": drop["parsed_label"],
                    "full_correct": full["correct"],
                    "drop_correct": drop["correct"],
                }
            )
    for action_id in HELD_OUT_ACTIONS:
        subset = [c for c in clips if c["action_id"] == action_id]
        if not subset:
            continue
        row = {
            "action_id": action_id,
            "action": subset[0]["action"],
            "total": len(subset),
        }
        for condition in ("full", "mesh_only_tokens"):
            correct = sum(
                indexed[c["sequence_id"], condition]["correct"] for c in subset
            )
            row[condition] = {"correct": correct, "accuracy": correct / len(subset)}
        per_class.append(row)
    improved, worsened = transitions[False, True], transitions[True, False]
    discordant = improved + worsened
    p_value = (
        min(
            1.0,
            2
            * sum(
                math.comb(discordant, i) / 2**discordant
                for i in range(min(improved, worsened) + 1)
            ),
        )
        if discordant
        else 1.0
    )
    # Clip-level paired bootstrap using equivalent multinomial counts; descriptive CI.
    samples = np.random.default_rng(0).multinomial(
        len(clips),
        [improved / len(clips), worsened / len(clips), 1 - discordant / len(clips)],
        size=10000,
    )
    ci = np.percentile(
        (samples[:, 0] - samples[:, 1]) / len(clips), [2.5, 97.5]
    ).tolist()
    return {
        "complete": True,
        "clips": len(clips),
        "conditions": conditions,
        "per_class": per_class,
        "paired": {
            "both_correct": transitions[True, True],
            "both_wrong": transitions[False, False],
            "improved": improved,
            "worsened": worsened,
            "changed_labels": len(changes),
            "accuracy_difference_drop_minus_full": (improved - worsened) / len(clips),
            "paired_clip_bootstrap_95_ci": ci,
            "mcnemar_exact_two_sided_p": p_value,
            "inference_scope": "paired clip counts; subject/camera correlation is not modeled",
        },
        "label_changes": changes,
    }
