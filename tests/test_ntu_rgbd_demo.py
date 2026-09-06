from __future__ import annotations

import json
import sys
from pathlib import Path


SCRIPTS_ROOT = Path(__file__).resolve().parents[1] / "data_preprocessing" / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from download_ntu_rgbd import (  # noqa: E402
    RemoteFile,
    download_remote_file,
    segment_ranges,
    selected_download_ids,
)
from run_ntu_rgbd_demo import (  # noqa: E402
    CONDITIONS,
    _clip_cache_matches,
    _exclude_official_missing_skeletons,
    _evaluation_scope,
    _prepare_manifest_path,
    _prediction_files,
    _predictions_path,
    _render_html,
    _select_shard_items,
    _select_shard_jobs,
    _select_report_clips,
    build_prompt,
    merge_prepare_manifests,
    summarize_benchmark,
    write_benchmark_report,
)


def test_downloader_selects_required_ntu60_archives() -> None:
    assert selected_download_ids(
        dataset="ntu60", modalities=("skeleton",), explicit_ids=None
    ) == (157,)
    assert selected_download_ids(
        dataset="ntu60", modalities=("rgb",), explicit_ids=None
    ) == tuple(range(125, 142))
    assert segment_ranges(40, 100, 2) == [(40, 69), (70, 99)]


def test_downloader_removes_stale_parts_for_complete_archive(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"complete")
    part_dir = tmp_path / ".archive.zip.parts"
    part_dir.mkdir()
    (part_dir / "part_000").write_bytes(b"stale")

    result = download_remote_file(
        None,
        RemoteFile(download_id=1, filename=archive.name, size=archive.stat().st_size),
        tmp_path,
        segments=2,
    )

    assert result == archive
    assert not part_dir.exists()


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


def test_html_uses_mobile_result_labels_and_inline_favicon() -> None:
    clip = {
        "sequence_id": "sample",
        "action": "pick up",
        "subject": 3,
        "viewpoint": "camera 1",
    }
    prediction_map = {
        ("sample", condition): {
            "condition": condition,
            "action": "pick up",
            "parsed_label": "pick up",
            "correct": True,
            "evidence": "bends and rises",
            "elapsed_seconds": 1.0,
        }
        for condition in CONDITIONS
    }
    html = _render_html(
        manifest={"split": "ntu60_48_cs"},
        cards=[
            {
                "clip": clip,
                "videos": {condition: f"{condition}.webm" for condition in CONDITIONS},
                "posters": {condition: f"{condition}.png" for condition in CONDITIONS},
            }
        ],
        prediction_map=prediction_map,
        prompts={condition: "prompt" for condition in CONDITIONS},
    )

    assert '<link rel="icon" href="data:,">' in html
    assert html.count('data-label="Prediction"') == 4
    assert html.count('data-label="Final evidence"') == 4
    assert html.count('data-label="Latency"') == 4


def test_benchmark_html_uses_inline_favicon(tmp_path: Path) -> None:
    records = [
        {
            "condition": condition,
            "action": "pick up",
            "parsed_label": "pick up",
            "correct": True,
            "elapsed_seconds": 1.0,
        }
        for condition in CONDITIONS
    ]
    report_path = write_benchmark_report(
        output_root=tmp_path,
        manifest={
            "action_labels": ["pick up"],
            "samples_per_class": 1,
            "split": "ntu60_48_cs",
        },
        records=records,
    )

    html = report_path.read_text()
    assert '<link rel="icon" href="data:,">' in html
    assert "overflow-x:auto" in html


def test_full_benchmark_html_describes_complete_protocol(tmp_path: Path) -> None:
    records = [
        {
            "condition": condition,
            "action": "pick up",
            "parsed_label": "pick up",
            "correct": True,
            "elapsed_seconds": 1.0,
        }
        for condition in CONDITIONS
    ]
    manifest = {
        "action_labels": ["pick up"],
        "samples_per_class": 0,
        "split": "ntu60_48_cs",
        "clips": [{"sequence_id": "sample"}],
    }

    report_path = write_benchmark_report(
        output_root=tmp_path,
        manifest=manifest,
        records=records,
    )

    html = report_path.read_text()
    assert "complete protocol test set (1 clip)" in html
    assert "balanced 0-sample-per-class" not in html
    assert _evaluation_scope(manifest) == "complete protocol test set (1 clip)"


def test_evaluation_scope_reports_official_exclusions() -> None:
    manifest = {
        "samples_per_class": 0,
        "clips": [{}] * 3291,
        "selected_clips_before_exclusions": 3312,
        "excluded_clips": [{}] * 21,
    }

    assert _evaluation_scope(manifest) == (
        "complete protocol test set (3,291 clips; 21 official missing/incomplete "
        "skeleton clips excluded from 3,312 selected)"
    )


def test_prepare_shards_merge_without_duplicates(tmp_path: Path) -> None:
    common = {
        "name": "full",
        "dataset": "NTU RGB+D 60",
        "split": "ntu60_48_cs",
        "protocol_split": "test",
        "conditions": list(CONDITIONS),
        "action_ids": [4, 6],
        "action_labels": ["brush hair", "pick up"],
        "samples_per_class": 0,
        "selected_clips_before_exclusions": 5,
        "total_clips": 4,
        "excluded_clips": [
            {
                "sequence_id": "S003A004",
                "action_id": 4,
                "reason": "official_missing_or_incomplete_skeleton",
            }
        ],
        "exclusion_policy": {
            "reason": "official_missing_or_incomplete_skeleton",
            "count": 1,
        },
        "shard_count": 2,
        "prepare_pipeline_version": "ntu60_mhr_draction_v1",
        "draction": {"weight_name": "candidate"},
    }
    shard_clips = [
        [
            {"sequence_id": "S002A004", "action_id": 4},
            {"sequence_id": "S002A006", "action_id": 6},
        ],
        [
            {"sequence_id": "S001A004", "action_id": 4},
            {"sequence_id": "S001A006", "action_id": 6},
        ],
    ]
    for shard_index, clips in enumerate(shard_clips):
        path = _prepare_manifest_path(
            tmp_path,
            shard_count=2,
            shard_index=shard_index,
        )
        path.write_text(
            json.dumps({**common, "shard_index": shard_index, "clips": clips})
        )

    merged = merge_prepare_manifests({"output_root": str(tmp_path)})

    assert merged["prepare_shards"] == 2
    assert merged["selected_clips_before_exclusions"] == 5
    assert len(merged["excluded_clips"]) == 1
    assert [clip["sequence_id"] for clip in merged["clips"]] == [
        "S001A004",
        "S002A004",
        "S001A006",
        "S002A006",
    ]
    assert _select_shard_items(list(range(6)), shard_count=2, shard_index=1) == [1, 3, 5]
    assert json.loads((tmp_path / "manifest.json").read_text())["total_clips"] == 4


def test_official_missing_skeletons_are_excluded_before_sharding(tmp_path: Path) -> None:
    from preprocessing.datasets.ntu_rgbd import NTUSampleId, NTUSequence

    def sequence(sequence_id: str) -> NTUSequence:
        ids = NTUSampleId.parse(sequence_id)
        return NTUSequence(
            sequence_id=sequence_id,
            ids=ids,
            action="brush hair",
            rgb_path=tmp_path / f"{sequence_id}_rgb.avi",
            skeleton_path=tmp_path / f"{sequence_id}.skeleton",
        )

    valid, excluded = _exclude_official_missing_skeletons(
        [
            sequence("S001C001P003R001A004"),
            sequence("S004C002P020R001A004"),
        ]
    )

    assert [item.sequence_id for item in valid] == ["S001C001P003R001A004"]
    assert [item["sequence_id"] for item in excluded] == ["S004C002P020R001A004"]
    assert excluded[0]["reason"] == "official_missing_or_incomplete_skeleton"


def test_sharded_prediction_paths_are_discoverable(tmp_path: Path) -> None:
    assert _predictions_path(tmp_path, shard_count=1, shard_index=0).name == "predictions.jsonl"
    shard0 = _predictions_path(tmp_path, shard_count=2, shard_index=0)
    shard1 = _predictions_path(tmp_path, shard_count=2, shard_index=1)
    shard1.touch()
    shard0.touch()

    assert _prediction_files(tmp_path) == [shard0, shard1]


def test_shard_assignment_is_stable_after_resuming() -> None:
    jobs = [
        ({"sequence_id": f"clip-{index}"}, "rgb")
        for index in range(6)
    ]
    original = _select_shard_jobs(
        jobs,
        completed=set(),
        shard_count=2,
        shard_index=0,
    )
    resumed = _select_shard_jobs(
        jobs,
        completed={("clip-0", "rgb")},
        shard_count=2,
        shard_index=0,
    )

    assert [job[0]["sequence_id"] for job in original] == ["clip-0", "clip-2", "clip-4"]
    assert [job[0]["sequence_id"] for job in resumed] == ["clip-2", "clip-4"]
