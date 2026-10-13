"""No missing/duplicate condition rows, labels or resampled source frames."""

import pytest

from motion_understanding.inference.ntu_mesh_token_condition_evaluation import (
    four_condition_summary,
    validate_condition_coverage,
)
from motion_understanding.inference.qwen_mesh_token_conditions import CONDITIONS


def fixture():
    clips = [
        {"sequence_id": "a", "action": "clapping", "frame_indices": [1, 4]},
        {"sequence_id": "b", "action": "pick up", "frame_indices": [0, 8]},
    ]
    rows = [
        {
            "sequence_id": clip["sequence_id"],
            "condition": condition,
            "action": clip["action"],
            "source_frame_indices": clip["frame_indices"],
        }
        for clip in clips
        for condition in CONDITIONS
    ]
    return clips, rows


def test_complete_coverage_and_reject_missing_duplicate_extra_rows():
    clips, rows = fixture()
    assert len(validate_condition_coverage(clips, rows)) == 8
    for invalid in (
        rows[:-1],
        rows + [rows[0]],
        rows + [{**rows[0], "sequence_id": "c"}],
    ):
        with pytest.raises(ValueError, match="exactly one"):
            validate_condition_coverage(clips, invalid)


def test_original_sampling_and_labels_cannot_change():
    clips, rows = fixture()
    for patch in ({"source_frame_indices": [1, 5]}, {"action": "pick up"}):
        with pytest.raises(ValueError, match="sampling changed"):
            validate_condition_coverage(clips, [{**rows[0], **patch}, *rows[1:]])


def test_invalid_outputs_stay_in_denominator_and_pairings_remain_separate():
    clips, rows = fixture()
    for clip in clips:
        clip["action_id"] = 10 if clip["sequence_id"] == "a" else 6
    correct = {
        "full": [True, False],
        "mesh_only_tokens": [False, True],
        "background_merge": [False, False],
        "cropped_input": [True, True],
    }
    for row in rows:
        row["correct"] = correct[row["condition"]][
            0 if row["sequence_id"] == "a" else 1
        ]
        row["parsed_label"] = row["action"] if row["correct"] else None
        row.update(
            valid_json=row["correct"],
            ended_with_eos=True,
            token_counts={"language_visual_tokens_kept": 2},
        )
    result = four_condition_summary(clips, rows)
    assert result["conditions"]["background_merge"]["total"] == 2
    assert result["conditions"]["background_merge"]["invalid_labels"] == 2
    assert result["paired_against_full"]["mesh_only_tokens"]["improved"] == 1
    assert result["paired_against_full"]["mesh_only_tokens"]["worsened"] == 1
    assert (
        result["paired_against_full"]["background_merge"][
            "accuracy_difference_condition_minus_full"
        ]
        == -0.5
    )
    assert (
        result["paired_against_full"]["cropped_input"][
            "accuracy_difference_condition_minus_full"
        ]
        == 0.5
    )
