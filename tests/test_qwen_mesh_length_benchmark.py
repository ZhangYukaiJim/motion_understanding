"""Length-workload provenance and matched timing aggregation contracts."""

from copy import deepcopy

import pytest

from motion_understanding.inference.qwen_mesh_length_benchmark import (
    CONDITIONS, frame_indices, summarize, workload_hash,
)


def fixture():
    contract = {
        "frame_counts": [4], "sequence_ids": ["a", "b"],
        "protocol": {"repeats": 3, "warmups": 1, "output_tokens": 64},
        "workloads": {c: {"4": {"source_sample_indices": [0, 4, 7, 11]}} for c in ("a", "b")},
    }
    records = []
    for clip, full_time in (("a", 2), ("b", 4)):
        for condition in CONDITIONS:
            full = condition == "full"
            for repeat in range(-1, 3):
                records.append({
                    "sequence_id": clip, "number_of_frames": 4, "condition": condition,
                    "repeat": repeat, "kind": "warmup" if repeat < 0 else "measured",
                    "order": 0 if full else 1,
                    "mode": "fixed_64", "profiled": False,
                    "workload_sha256": workload_hash(contract["workloads"][clip]["4"]),
                    "generated_tokens": 64, "cached_decode_steps": 63, "generated_ids": [1] * 64,
                    "language_prefix_length": 24 if full else 12,
                    "token_counts": {
                        "vision_tokens_full": 64, "vision_tokens_kept": 64 if full else 16,
                        "language_visual_tokens_full": 16, "language_visual_tokens_kept": 16 if full else 4,
                        "frame_vision_tokens_full": [16] * 4,
                        "frame_vision_tokens_kept": [16 if full else 4] * 4,
                        "mesh_groups_omitted": 0,
                    },
                    "times_seconds": {k: full_time if full else full_time/2 for k in (
                        "model_total", "decoded_images_to_output", "model_prefill_completion",
                    )},
                    "peak_allocated_gib_per_gpu": [3, 4],
                })
    return contract, records


def test_length_construction_preserves_order_and_equal_repetition():
    assert frame_indices(4) == [0, 4, 7, 11]
    assert frame_indices(12) == list(range(12))
    assert frame_indices(96) == [i for i in range(12) for _ in range(8)]
    with pytest.raises(ValueError, match="positive"):
        frame_indices(0)


def test_throughput_uses_mean_latency_not_mean_of_clip_throughputs():
    contract, records = fixture()
    result = summarize(records, contract)
    point = result["points"][0]
    assert point["conditions"]["full"]["model_videos_per_second"] == pytest.approx(1/3)
    assert point["conditions"]["full"]["model_frames_per_second"] == pytest.approx(4/3)
    assert point["model_speedup"] == 2
    assert result["measured_requests"] == 12
    assert result["warmup_requests"] == 4


@pytest.mark.parametrize("problem", ["missing", "duplicate", "hash", "decode", "text", "order"])
def test_invalid_or_unmatched_results_cannot_be_reported_complete(problem):
    contract, records = fixture()
    records = deepcopy(records)
    if problem == "missing":
        records.pop()
    elif problem == "duplicate":
        records.append(records[0])
    elif problem == "hash":
        records[0]["workload_sha256"] = "changed"
    elif problem == "decode":
        records[0]["cached_decode_steps"] = 64
    elif problem == "text":
        for r in records:
            if r["condition"] == "mesh_only_tokens":
                r["language_prefix_length"] = 11
    elif problem == "order":
        records[0]["order"] = 1
    with pytest.raises(ValueError):
        summarize(records, contract)
