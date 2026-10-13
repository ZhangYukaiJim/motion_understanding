"""Workload construction and complete-pair audits for input-length timings."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import statistics

import numpy as np


CONDITIONS = ("full", "mesh_only_tokens")


def frame_indices(number: int, available: int = 12) -> list[int]:
    """Subsample endpoints, or repeat adjacent frames without changing order.

    Longer workloads control sequence length; they are not new rendered frames.
    Multiples of `available` repeat every source frame equally often.
    """
    if number < 1 or available < 1:
        raise ValueError("Frame counts must be positive")
    if number <= available:
        return np.rint(np.linspace(0, available - 1, number)).astype(int).tolist()
    return [i * available // number for i in range(number)]


def workload_hash(workload: dict) -> str:
    return hashlib.sha256(
        json.dumps(workload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def summarize(records: list[dict], contract: dict) -> dict:
    """Fail closed on incomplete, duplicate, unmatched, or changed workloads."""
    lengths = contract["frame_counts"]
    clips = contract["sequence_ids"]
    protocol = contract["protocol"]
    repeats, warmups = protocol["repeats"], protocol["warmups"]
    expected = {
        (n, clip, condition, repeat)
        for n in lengths
        for clip in clips
        for condition in CONDITIONS
        for repeat in range(-warmups, repeats)
    }
    keys = [
        (r["number_of_frames"], r["sequence_id"], r["condition"], r["repeat"])
        for r in records
    ]
    if set(keys) != expected or any(n != 1 for n in Counter(keys).values()):
        raise ValueError("Incomplete or duplicate matched timing coverage")
    identities = {}
    for r in records:
        n, clip, condition, repeat = (
            r["number_of_frames"], r["sequence_id"], r["condition"], r["repeat"]
        )
        workload = contract["workloads"][clip][str(n)]
        if r["workload_sha256"] != workload_hash(workload):
            raise ValueError("Timing workload differs from recorded source frames")
        if (
            r["generated_tokens"] != protocol["output_tokens"]
            or len(r["generated_ids"]) != protocol["output_tokens"]
            or r["cached_decode_steps"] != protocol["output_tokens"] - 1
            or r["mode"] != "fixed_64"
            or r["profiled"]
            or r["kind"] != ("warmup" if repeat < 0 else "measured")
        ):
            raise ValueError("Output work or timing protocol is not matched")
        if not all(math.isfinite(t) and t > 0 for t in r["times_seconds"].values()):
            raise ValueError("Invalid timing value")
        counts = r["token_counts"]
        full, kept = (
            counts["language_visual_tokens_full"],
            counts["language_visual_tokens_kept"],
        )
        if (
            len(counts["frame_vision_tokens_full"]) != n
            or len(counts["frame_vision_tokens_kept"]) != n
            or counts["mesh_groups_omitted"] != 0
            or not 0 < kept <= full
            or (condition == "full" and kept != full)
        ):
            raise ValueError("Unexpected frame/token inventory")
        identity = (counts, r["language_prefix_length"])
        case = (n, clip, condition)
        if case in identities and identity != identities[case]:
            raise ValueError("Token counts changed between repetitions")
        identities[case] = identity
    for n in lengths:
        for clip in clips:
            a, b = (identities[n, clip, c] for c in CONDITIONS)
            if (
                a[0]["vision_tokens_full"] != b[0]["vision_tokens_full"]
                or a[0]["language_visual_tokens_full"]
                != b[0]["language_visual_tokens_full"]
                or a[1] - a[0]["language_visual_tokens_kept"]
                != b[1] - b[0]["language_visual_tokens_kept"]
            ):
                raise ValueError("Full/drop input or retained text differs")
            for repeat in range(-warmups, repeats):
                pair = [
                    r for r in records
                    if (r["number_of_frames"], r["sequence_id"], r["repeat"])
                    == (n, clip, repeat)
                ]
                if sorted(r["order"] for r in pair) != [0, 1]:
                    raise ValueError("Invalid paired request order")

    points, cases = [], []
    for n in lengths:
        point = {"number_of_frames": n, "conditions": {}}
        for condition in CONDITIONS:
            clip_cases = []
            for clip in clips:
                trials = [r for r in records if (
                    r["number_of_frames"], r["sequence_id"], r["condition"], r["kind"]
                ) == (n, clip, condition, "measured")]
                medians = {
                    phase: statistics.median(r["times_seconds"][phase] for r in trials)
                    for phase in trials[0]["times_seconds"]
                }
                case = {
                    "number_of_frames": n, "sequence_id": clip, "condition": condition,
                    "median_seconds": medians,
                    "model_seconds_iqr": np.percentile(
                        [r["times_seconds"]["model_total"] for r in trials], [25, 75]
                    ).tolist(),
                    "prefix_tokens": trials[0]["language_prefix_length"],
                    "visual_tokens": trials[0]["token_counts"]["language_visual_tokens_kept"],
                    "peak_allocated_gib_per_gpu": [
                        max(r["peak_allocated_gib_per_gpu"][gpu] for r in trials)
                        for gpu in (0, 1)
                    ],
                }
                clip_cases.append(case)
                cases.append(case)
            mean = {
                phase: statistics.mean(c["median_seconds"][phase] for c in clip_cases)
                for phase in clip_cases[0]["median_seconds"]
            }
            point["conditions"][condition] = {
                "mean_clip_median_seconds": mean,
                "model_frames_per_second": n / mean["model_total"],
                "model_videos_per_second": 1 / mean["model_total"],
                "including_processor_frames_per_second": n / mean["decoded_images_to_output"],
                "including_processor_videos_per_second": 1 / mean["decoded_images_to_output"],
                "mean_visual_tokens": statistics.mean(c["visual_tokens"] for c in clip_cases),
                "mean_prefix_tokens": statistics.mean(c["prefix_tokens"] for c in clip_cases),
                "max_sum_per_gpu_peak_allocated_gib": max(
                    sum(c["peak_allocated_gib_per_gpu"]) for c in clip_cases
                ),
            }
        full, drop = (point["conditions"][c] for c in CONDITIONS)
        point["model_speedup"] = full["mean_clip_median_seconds"]["model_total"] / drop["mean_clip_median_seconds"]["model_total"]
        point["including_processor_speedup"] = full["mean_clip_median_seconds"]["decoded_images_to_output"] / drop["mean_clip_median_seconds"]["decoded_images_to_output"]
        point["prefill_speedup"] = full["mean_clip_median_seconds"]["model_prefill_completion"] / drop["mean_clip_median_seconds"]["model_prefill_completion"]
        # Descriptive paired workload bootstrap, not inference over all NTU videos.
        rng = np.random.default_rng(0)
        indices = rng.integers(0, len(clips), (10000, len(clips)))
        times = {
            c: np.array([x["median_seconds"]["model_total"] for x in cases
                         if x["number_of_frames"] == n and x["condition"] == c])
            for c in CONDITIONS
        }
        ratio = times["full"][indices].mean(1) / times["mesh_only_tokens"][indices].mean(1)
        point["descriptive_paired_workload_speedup_95_interval"] = np.percentile(ratio, [2.5, 97.5]).tolist()
        points.append(point)
    return {
        "complete": True, "measured_requests": len(clips) * len(lengths) * 2 * repeats,
        "warmup_requests": len(clips) * len(lengths) * 2 * warmups,
        "points": points, "cases": cases,
    }
