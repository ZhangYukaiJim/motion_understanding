from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "data_preprocessing" / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from run_penn_action_mesh_demo import (  # noqa: E402
    CONDITION_LABELS,
    INFERENCE_PIPELINE_VERSION,
    PREPARE_PIPELINE_VERSION,
    _frame_cache_matches,
    _pad_bbox,
    _prediction_cache_matches,
    _set_current_cuda_device,
    _render_html,
    build_prompt,
    parse_closed_set_label,
    summarize_predictions,
)


def test_closed_set_prompt_and_parser_accept_json_and_plain_text() -> None:
    labels = ["push_ups", "jumping_jacks", "tennis_serve"]
    prompt = build_prompt("closed_set", action_labels=labels)

    assert "push_ups" in prompt
    assert parse_closed_set_label('{"label":"jumping_jacks"}', action_labels=labels) == "jumping_jacks"
    assert parse_closed_set_label("Label: tennis serve", action_labels=labels) == "tennis_serve"
    assert parse_closed_set_label("possibly push ups or tennis serve", action_labels=labels) is None


def test_pad_bbox_clips_to_image_extent() -> None:
    padded = _pad_bbox(
        np.array([2.0, 4.0, 18.0, 24.0], dtype=np.float32),
        image_size=(20, 30),
        fraction=0.25,
    )

    np.testing.assert_allclose(padded, np.array([0.0, 0.0, 20.0, 29.0], dtype=np.float32))


def test_frame_cache_requires_matching_version_and_source_index() -> None:
    metadata = {"pipeline_version": PREPARE_PIPELINE_VERSION, "source_frame_index": 12}

    assert _frame_cache_matches(metadata, source_frame_index=12)
    assert not _frame_cache_matches(metadata, source_frame_index=11)
    assert not _frame_cache_matches({"source_frame_index": 12}, source_frame_index=12)


def test_prediction_cache_requires_prompt_version_and_frame_indices() -> None:
    clip = {
        "action": "push_ups",
        "frames": [{"source_frame_index": 2}, {"source_frame_index": 9}],
    }
    record = {
        "pipeline_version": INFERENCE_PIPELINE_VERSION,
        "action": "push_ups",
        "source_frame_indices": [2, 9],
        "condition": "mesh_only",
        "prompt_mode": "closed_set",
    }

    assert _prediction_cache_matches(record, clip=clip)
    assert not _prediction_cache_matches({**record, "source_frame_indices": [2, 8]}, clip=clip)
    assert not _prediction_cache_matches({**record, "pipeline_version": "old"}, clip=clip)


def test_set_current_cuda_device_uses_requested_index(monkeypatch) -> None:
    selected = []
    monkeypatch.setattr("run_penn_action_mesh_demo.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("run_penn_action_mesh_demo.torch.cuda.device_count", lambda: 2)
    monkeypatch.setattr("run_penn_action_mesh_demo.torch.cuda.set_device", selected.append)

    _set_current_cuda_device("cuda:1")

    assert selected == [1]


def test_summarize_predictions_reports_per_condition_accuracy() -> None:
    records = [
        {"prompt_mode": "open_ended", "condition": "rgb", "correct": None},
        {"prompt_mode": "closed_set", "condition": "rgb", "correct": True},
        {"prompt_mode": "closed_set", "condition": "rgb", "correct": False},
        {"prompt_mode": "closed_set", "condition": "mesh_only", "correct": True},
    ]

    summary = summarize_predictions(records)

    assert summary["closed_set_predictions"] == 3
    assert summary["by_condition"]["rgb"] == {"correct": 1, "total": 2, "accuracy": 0.5}
    assert summary["by_condition"]["mesh_only"] == {"correct": 1, "total": 1, "accuracy": 1.0}


def test_render_html_includes_three_videos_prompts_and_accuracy() -> None:
    clip = {"sequence_id": "0001", "action": "push_ups", "viewpoint": "right"}
    cards = [
        {
            "clip": clip,
            "videos": {
                "rgb": "assets/0001/rgb.webm",
                "mesh_overlay": "assets/0001/mesh_overlay.webm",
                "mesh_only": "assets/0001/mesh_only.webm",
            },
            "posters": {
                "rgb": "assets/0001/rgb.png",
                "mesh_overlay": "assets/0001/mesh_overlay.png",
                "mesh_only": "assets/0001/mesh_only.png",
            },
        }
    ]
    prediction_map = {}
    for condition in CONDITION_LABELS:
        prediction_map[("0001", condition, "open_ended")] = {
            "prompt_mode": "open_ended",
            "condition": condition,
            "response": f"open response for {condition}",
            "correct": None,
        }
        prediction_map[("0001", condition, "closed_set")] = {
            "prompt_mode": "closed_set",
            "condition": condition,
            "parsed_label": "push_ups",
            "correct": True,
        }

    html = _render_html(
        manifest={"action_labels": ["push_ups", "squats"]},
        cards=cards,
        prediction_map=prediction_map,
    )

    assert html.count("<video ") == 3
    assert html.count('preload="none"') == 3
    assert html.count('source src="assets/0001/') == 3
    assert html.count('poster="assets/0001/') == 3
    assert "waitUntilPlayable" in html
    assert "video.preload='auto';video.load()" in html
    assert "await Promise.all(videos.map(waitUntilPlayable))" in html
    assert "await Promise.all(videos.map(video=>video.play()))" in html
    assert html.count("1/1 (100.0%)") == 3
    assert "open response for mesh_only" in html
    assert '<option value="push_ups">push ups</option>' in html
    assert '<option value="squats">' not in html
