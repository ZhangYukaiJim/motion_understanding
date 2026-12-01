"""Four-condition curves must use complete, matched and unchanged workloads."""

from copy import deepcopy

import pytest

from motion_understanding.inference.qwen_mesh_four_condition_lengths import (
    CONDITIONS,
    summarize,
)
from motion_understanding.inference.qwen_mesh_length_benchmark import (
    frame_indices,
    workload_hash,
)


def fixture():
    def counts(condition, n):
        full = 4 if condition == "cropped_input" else 16
        kept = 4 if condition in ("cropped_input", "tome_r4") else full
        result = {
            "vision_tokens_full": full * n,
            "vision_tokens_kept": kept * n,
            "language_visual_tokens_full": full * n // 4,
            "language_visual_tokens_kept": kept * n // 4,
            "frame_vision_tokens_full": [full] * n,
            "frame_vision_tokens_kept": [kept] * n,
        }
        if condition == "tome_r4":
            result.update(
                tome_r=4,
                frame_groups_after_each_layer=[[2] * n, [1] * n],
                source_groups_conserved=True,
                frame_group_mass=[4] * n,
                frame_source_assignment=[[0] * 4 for _ in range(n)],
                frame_final_anchors=[[0] for _ in range(n)],
                frame_final_group_masses=[[4] for _ in range(n)],
                vision_token_mass=16 * n,
            )
        else:
            result["mesh_groups_omitted"] = 0
        return result

    references = {}
    records = []
    workloads = {}
    for seq, base_time in (("a", 2), ("b", 4)):
        references[seq], workloads[seq] = {}, {}
        for condition in CONDITIONS:
            references[seq][condition] = {
                "token_counts": counts(condition, 12),
                "generated_ids": list(range(64)),
                "image_grid_thw": [
                    [1, 2, 2] if condition == "cropped_input" else [1, 4, 4]
                    for _ in range(12)
                ],
                "anchors": [
                    {
                        "frame": i,
                        "background_total": 4,
                        "retained_background_indices": [0, 1, 2, 3],
                    }
                    for i in range(12)
                ],
                "crop_metadata": [{"bbox_xyxy": [i, 0, i + 2, 2]} for i in range(12)]
                if condition == "cropped_input"
                else None,
            }
        for n in (4, 12, 24):
            indices = frame_indices(n)
            workloads[seq][str(n)] = {"source_sample_indices": indices}
            for order, condition in enumerate(CONDITIONS):
                source = references[seq][condition]
                for repeat in (-1, 0, 1, 2):
                    record = {
                        "sequence_id": seq,
                        "number_of_frames": n,
                        "condition": condition,
                        "repeat": repeat,
                        "order": order,
                        "kind": "warmup" if repeat < 0 else "measured",
                        "mode": "fixed_64",
                        "profiled": False,
                        "generated_tokens": 64,
                        "cached_decode_steps": 63,
                        "generated_ids": list(range(64)),
                        "workload_sha256": workload_hash(workloads[seq][str(n)]),
                        "token_counts": counts(condition, n),
                        "image_grid_thw": [
                            source["image_grid_thw"][i] for i in indices
                        ],
                        "crop_metadata": [source["crop_metadata"][i] for i in indices]
                        if condition == "cropped_input"
                        else None,
                        "language_prefix_length": counts(condition, n)[
                            "language_visual_tokens_kept"
                        ]
                        + 20,
                        "times_seconds": {
                            "model_total": base_time,
                            "decoded_images_to_output": base_time + 1,
                        },
                        "peak_allocated_gib_per_gpu": [3, 4],
                    }
                    if condition == "deep32":
                        record["anchors"] = [
                            {**source["anchors"][i], "frame": frame}
                            for frame, i in enumerate(indices)
                        ]
                    records.append(record)
    return records, {
        "frame_counts": [4, 12, 24],
        "sequence_ids": ["a", "b"],
        "warmups": 1,
        "repeats": 3,
        "workloads": workloads,
        "reference_12": references,
        "vision_depth": 2,
    }


def test_complete_aggregation_keeps_frame_and_video_units_separate():
    records, contract = fixture()
    result = summarize(records, contract)
    assert result["measured_requests"] == 72
    assert result["warmup_requests"] == 24
    cost = result["points"][-1]["conditions"]["full"]
    assert cost["model_frames_per_second"] == 8
    assert cost["model_videos_per_second"] == pytest.approx(1 / 3)
    assert cost["including_processor_frames_per_second"] == 6


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate",
        "decode",
        "ids",
        "hash",
        "text",
        "anchors",
        "crop",
        "tokens",
        "order",
    ],
)
def test_invalid_sweeps_cannot_produce_final_curves(problem):
    records, contract = fixture()
    records = deepcopy(records)
    if problem == "missing":
        records.pop()
    elif problem == "duplicate":
        records.append(records[0])
    elif problem == "decode":
        records[0]["cached_decode_steps"] = 64
    elif problem == "ids":
        records[0]["generated_ids"][0] = -1
    elif problem == "hash":
        records[0]["workload_sha256"] = "changed"
    elif problem == "text":
        records[0]["language_prefix_length"] += 1
    elif problem == "anchors":
        row = next(r for r in records if r["condition"] == "deep32")
        row["anchors"][0]["retained_background_indices"] = [0, 1, 2]
    elif problem == "crop":
        row = next(r for r in records if r["condition"] == "cropped_input")
        row["crop_metadata"][0]["bbox_xyxy"][0] += 1
    elif problem == "tokens":
        records[0]["token_counts"]["frame_vision_tokens_full"][0] -= 4
    elif problem == "order":
        records[0]["order"] = 1
    with pytest.raises(ValueError):
        summarize(records, contract)


def test_endpoint_legend_order_is_based_on_measured_throughput(monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("plot_ntu_mesh_four_condition_lengths")
    points = [
        {
            "number_of_frames": 96,
            "conditions": {
                c: {"model_frames_per_second": value}
                for c, value in zip(CONDITIONS, [15, 37, 20, 26])
            },
        }
    ]
    assert module.endpoint_order(points) == [
        "deep32",
        "cropped_input",
        "tome_r4",
        "full",
    ]


def test_resume_restarts_partial_cases_including_all_warmups(monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("benchmark_ntu_mesh_four_condition_lengths")
    records, contract = fixture()
    partial = [
        r
        for r in records
        if not (
            r["sequence_id"] == "a"
            and r["number_of_frames"] == 4
            and r["condition"] == "full"
            and r["repeat"] == 0
        )
    ]
    complete, retained = runner.completed_case_records(partial, contract)
    assert len(complete) == 5
    assert ("a", 4) not in complete
    assert len(retained) == 80
    assert not any(
        (r["sequence_id"], r["number_of_frames"]) == ("a", 4) for r in retained
    )
    with pytest.raises(ValueError, match="Duplicate"):
        runner.completed_case_records(records + [records[0]], contract)
