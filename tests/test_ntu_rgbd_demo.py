from __future__ import annotations

import sys
from pathlib import Path


SCRIPTS_ROOT = Path(__file__).resolve().parents[1] / "data_preprocessing" / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from download_ntu_rgbd import selected_download_ids  # noqa: E402
from run_ntu_rgbd_demo import (  # noqa: E402
    CONDITIONS,
    _clip_cache_matches,
    _select_report_clips,
    build_prompt,
    summarize_benchmark,
)


def test_downloader_selects_required_ntu60_archives() -> None:
    assert selected_download_ids(
        dataset="ntu60", modalities=("skeleton",), explicit_ids=None
    ) == (157,)
    assert selected_download_ids(
        dataset="ntu60", modalities=("rgb",), explicit_ids=None
    ) == tuple(range(125, 142))


def test_condition_specific_prompt_explains_draction_and_mhr() -> None:
    labels = ["brush hair", "pick up"]

    overlay = build_prompt(condition="mesh_overlay", action_labels=labels)
    mesh_only = build_prompt(condition="mesh_only", action_labels=labels)
    draction = build_prompt(condition="draction", action_labels=labels)

    assert "neutral-gray shaded 3D human meshes" in overlay
    assert "background and all manipulated objects were intentionally removed" in mesh_only
    assert "released pretrained SkeletonLLM DrAction renderer" in draction
    assert "Do not reveal the intermediate reasoning" in draction
    assert "Reference examples:" in draction
    assert set(CONDITIONS) == {"rgb", "mesh_overlay", "mesh_only", "draction"}


def test_clip_cache_requires_all_condition_files(tmp_path: Path) -> None:
    condition_paths = {}
    for condition in CONDITIONS:
        path = tmp_path / f"{condition}.png"
        path.touch()
        condition_paths[condition] = str(path)
    payload = {
        "pipeline_version": "ntu60_mhr_draction_v1",
        "frames": [{"condition_paths": condition_paths}],
    }

    assert _clip_cache_matches(payload)
    (tmp_path / "draction.png").unlink()
    assert not _clip_cache_matches(payload)


def test_benchmark_summary_and_report_selection() -> None:
    records = []
    for condition in CONDITIONS:
        records.extend(
            [
                {
                    "condition": condition,
                    "action": "pick up",
                    "parsed_label": "pick up",
                    "correct": True,
                    "elapsed_seconds": 1.0,
                },
                {
                    "condition": condition,
                    "action": "brush hair",
                    "parsed_label": "pick up",
                    "correct": False,
                    "elapsed_seconds": 3.0,
                },
            ]
        )

    summary = summarize_benchmark(records, action_labels=["pick up", "brush hair"])

    assert summary["conditions"]["rgb"]["accuracy"] == 0.5
    assert summary["conditions"]["rgb"]["mean_seconds"] == 2.0
    assert summary["conditions"]["rgb"]["confusion"]["brush hair"]["pick up"] == 1

    clips = [
        {"sequence_id": "a1", "action": "a"},
        {"sequence_id": "a2", "action": "a"},
        {"sequence_id": "b1", "action": "b"},
        {"sequence_id": "b2", "action": "b"},
    ]
    assert [clip["sequence_id"] for clip in _select_report_clips(clips, samples_per_class=1)] == [
        "a1",
        "b1",
    ]
