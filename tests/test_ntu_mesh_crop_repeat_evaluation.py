"""Fresh repeat coverage, invalid-answer accounting, and output reproducibility."""

from copy import deepcopy

import pytest

from motion_understanding.inference.ntu_mesh_crop_repeat_evaluation import (
    compare_repeat,
    crop_repeat_summary,
    validate_crop_repeat_coverage,
)


def fixture():
    clips = [
        {
            "sequence_id": s,
            "action": "clapping",
            "action_id": 10,
            "frame_indices": [0, 3],
        }
        for s in ("a", "b")
    ]
    records = []
    for clip, corrects in zip(clips, ((False, True), (True, True))):
        for condition, correct in zip(("full", "cropped_input"), corrects):
            records.append(
                {
                    "sequence_id": clip["sequence_id"],
                    "action": clip["action"],
                    "condition": condition,
                    "source_frame_indices": clip["frame_indices"],
                    "parsed_label": "clapping" if correct else None,
                    "correct": correct,
                    "valid_json": correct,
                    "ended_with_eos": True,
                    "token_counts": {"language_visual_tokens_kept": 2},
                    "response": '{"label":"clapping"}' if correct else "invalid",
                    "generated_ids": [1] if correct else [2],
                }
            )
    return clips, records


def test_pair_coverage_rejects_reused_missing_duplicate_and_resampled_rows():
    clips, rows = fixture()
    assert len(validate_crop_repeat_coverage(clips, rows)) == 4
    for invalid in (
        rows[:-1],
        rows + [rows[0]],
        [{**rows[0], "condition": "mesh_only_tokens"}, *rows[1:]],
    ):
        with pytest.raises(ValueError, match="exactly one"):
            validate_crop_repeat_coverage(clips, invalid)
    with pytest.raises(ValueError, match="sampling changed"):
        validate_crop_repeat_coverage(
            clips, [{**rows[0], "source_frame_indices": [1, 3]}, *rows[1:]]
        )


def test_crop_stats_keep_invalid_answers_and_correct_effect_direction():
    clips, rows = fixture()
    summary = crop_repeat_summary(clips, rows)
    assert summary["conditions"]["full"]["invalid_labels"] == 1
    assert summary["conditions"]["full"]["total"] == 2
    assert summary["paired"]["accuracy_difference_crop_minus_full"] == 0.5
    assert summary["paired"]["improved"] == 1
    assert summary["paired"]["worsened"] == 0
    assert summary["per_class"][0]["cropped_input"]["accuracy"] == 1.0


def test_repeat_distinguishes_evidence_changes_from_labels_and_token_ids():
    clips, old = fixture()
    fresh = deepcopy(old)
    fresh[1]["response"] = '{"label":"clapping", "evidence":"different"}'
    fresh[1]["generated_ids"] = [3]
    result = compare_repeat(clips, fresh, old)
    assert result["full"]["exact_response_matches"] == 2
    assert result["cropped_input"]["exact_response_matches"] == 1
    assert result["cropped_input"]["exact_generated_id_matches"] == 1
    assert result["cropped_input"]["parsed_label_matches"] == 2
    assert result["cropped_input"]["response_difference_clips"] == ["a"]


def test_repeat_does_not_invent_unrecorded_historical_token_ids():
    clips, old = fixture()
    fresh = deepcopy(old)
    for row in old:
        row.pop("generated_ids")
    result = compare_repeat(clips, fresh, old)
    assert result["full"]["previous_generated_ids_available"] == 0
    assert result["full"]["exact_generated_id_matches"] is None
    assert result["full"]["exact_response_matches"] == 2


def test_off_list_diagnostic_separates_grammar_and_preserves_raw_labels(monkeypatch):
    import importlib.util
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/summarize_ntu_mesh_crop_repeat.py"
    )
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("crop_repeat_report_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [
        {
            "condition": "cropped_input",
            "parsed_label": None,
            "action": "brush hair",
            "sequence_id": "a",
            "response": '```json\n{"label":"brushing hair","evidence":"moving"}\n```',
        },
        {
            "condition": "cropped_input",
            "parsed_label": None,
            "action": "clapping",
            "sequence_id": "b",
            "response": '{"label":"clapping","evidence":oops}',
        },
        {
            "condition": "full",
            "parsed_label": "brush hair",
            "action": "brush hair",
            "sequence_id": "a",
            "response": '{"label":"brush hair"}',
        },
    ]
    before = deepcopy(rows)
    result = module.label_diagnostics(rows)
    assert result["cropped_input"]["no_allowed_label"] == 2
    assert result["cropped_input"]["unparseable_json"] == 1
    assert result["cropped_input"]["off_list_labels"] == [
        {"label": "brushing hair", "count": 1}
    ]
    assert result["full"]["no_allowed_label"] == 0
    assert rows == before
