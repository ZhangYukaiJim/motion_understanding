"""Coverage and input-identity audits for the four-condition length sweep."""

from collections import Counter
import math
import statistics

from .ntu_mesh_tome_evaluation import validate_tome_counts
from .qwen_mesh_length_benchmark import frame_indices, workload_hash


CONDITIONS = ("full", "deep32", "tome_r4", "cropped_input")


def summarize(records, contract):
    lengths, clips = contract["frame_counts"], contract["sequence_ids"]
    warmups, repeats = contract["warmups"], contract["repeats"]
    expected = Counter(
        (clip, n, condition, repeat)
        for clip in clips
        for n in lengths
        for condition in CONDITIONS
        for repeat in range(-warmups, repeats)
    )
    actual = Counter(
        (r["sequence_id"], r["number_of_frames"], r["condition"], r["repeat"])
        for r in records
    )
    if actual != expected:
        raise ValueError("Incomplete or duplicate four-condition length coverage")
    identities, pair_orders = {}, {}
    for row in records:
        seq, n, condition, repeat = (
            row["sequence_id"],
            row["number_of_frames"],
            row["condition"],
            row["repeat"],
        )
        workload = contract["workloads"][seq][str(n)]
        if row["workload_sha256"] != workload_hash(workload):
            raise ValueError("Changed ordered input frames/hashes")
        if (
            row["mode"] != "fixed_64"
            or row["profiled"]
            or row["generated_tokens"] != 64
            or len(row["generated_ids"]) != 64
            or row["cached_decode_steps"] != 63
            or row["kind"] != ("warmup" if repeat < 0 else "measured")
            or any(
                not math.isfinite(t) or t <= 0 for t in row["times_seconds"].values()
            )
        ):
            raise ValueError("Unmatched decode work or invalid timed request")
        counts = row["token_counts"]
        full, kept = (
            counts["frame_vision_tokens_full"],
            counts["frame_vision_tokens_kept"],
        )
        if (
            len(full) != n
            or len(kept) != n
            or len(row["image_grid_thw"]) != n
            or any(
                t != 1 or h * w != tokens
                for (t, h, w), tokens in zip(row["image_grid_thw"], full)
            )
            or any(a % 4 or b % 4 or not 0 < b <= a for a, b in zip(full, kept))
            or sum(full) != counts["vision_tokens_full"]
            or sum(kept) != counts["vision_tokens_kept"]
            or sum(full) // 4 != counts["language_visual_tokens_full"]
            or sum(kept) // 4 != counts["language_visual_tokens_kept"]
        ):
            raise ValueError("Invalid frame/token inventory")
        if condition == "tome_r4":
            validate_tome_counts(counts, r=4, depth=contract["vision_depth"])
        elif counts["mesh_groups_omitted"] != 0:
            raise ValueError("Foreground groups were removed")
        if condition in ("full", "cropped_input") and kept != full:
            raise ValueError("Full/Crop must keep all of their native tokens")
        source = contract["reference_12"][seq][condition]
        indices = frame_indices(n)
        if any(
            counts[key] != [source["token_counts"][key][i] for i in indices]
            for key in ("frame_vision_tokens_full", "frame_vision_tokens_kept")
        ) or row["image_grid_thw"] != [source["image_grid_thw"][i] for i in indices]:
            raise ValueError("Length-scaled tokens/grids differ from original frames")
        if condition == "deep32":
            expected_anchors = [
                {**source["anchors"][i], "frame": frame}
                for frame, i in enumerate(indices)
            ]
            if row.get("anchors") != expected_anchors:
                raise ValueError(
                    "Deep32 anchors differ from the frozen per-frame selection"
                )
        if condition == "cropped_input":
            if row["crop_metadata"] != [source["crop_metadata"][i] for i in indices]:
                raise ValueError("Crops differ from independently audited source boxes")
        case = seq, n, condition
        identity = (
            counts,
            row["generated_ids"],
            row["language_prefix_length"],
            row["image_grid_thw"],
            row["crop_metadata"],
        )
        if identities.setdefault(case, identity) != identity:
            raise ValueError("Repeated token inventory or generated IDs changed")
        pair_orders.setdefault((seq, n, repeat), []).append(row["order"])
        if n == 12 and row["generated_ids"] != source["generated_ids"]:
            raise ValueError("Twelve-frame generated IDs differ from audited reference")
    if any(sorted(order) != list(range(4)) for order in pair_orders.values()):
        raise ValueError("Invalid four-condition request order")
    for seq in clips:
        for n in lengths:
            text_lengths = set()
            for condition in CONDITIONS:
                counts, _, prefix, _, _ = identities[seq, n, condition]
                text_lengths.add(prefix - counts["language_visual_tokens_kept"])
            if len(text_lengths) != 1:
                raise ValueError("Text tokens differ between conditions")
    points, cases = [], []
    for n in sorted(lengths):
        point = {"number_of_frames": n, "conditions": {}}
        for condition in CONDITIONS:
            current = []
            for seq in clips:
                trials = [
                    r
                    for r in records
                    if (
                        r["sequence_id"],
                        r["number_of_frames"],
                        r["condition"],
                        r["kind"],
                    )
                    == (seq, n, condition, "measured")
                ]
                medians = {
                    phase: statistics.median(r["times_seconds"][phase] for r in trials)
                    for phase in trials[0]["times_seconds"]
                }
                item = {
                    "sequence_id": seq,
                    "number_of_frames": n,
                    "condition": condition,
                    "median_seconds": medians,
                    "visual_tokens": trials[0]["token_counts"][
                        "language_visual_tokens_kept"
                    ],
                    "prefix_tokens": trials[0]["language_prefix_length"],
                    "peak_allocated_gib_per_gpu": [
                        max(r["peak_allocated_gib_per_gpu"][gpu] for r in trials)
                        for gpu in (0, 1)
                    ],
                }
                current.append(item)
                cases.append(item)
            times = {
                phase: statistics.mean(c["median_seconds"][phase] for c in current)
                for phase in current[0]["median_seconds"]
            }
            point["conditions"][condition] = {
                "mean_clip_median_seconds": times,
                "model_frames_per_second": n / times["model_total"],
                "model_videos_per_second": 1 / times["model_total"],
                "including_processor_frames_per_second": n
                / times["decoded_images_to_output"],
                "including_processor_videos_per_second": 1
                / times["decoded_images_to_output"],
                "mean_visual_tokens": statistics.mean(
                    c["visual_tokens"] for c in current
                ),
                "max_sum_per_gpu_peak_allocated_gib": max(
                    sum(c["peak_allocated_gib_per_gpu"]) for c in current
                ),
            }
        full = point["conditions"]["full"]["model_frames_per_second"]
        for condition in CONDITIONS:
            point["conditions"][condition]["model_speedup_vs_full"] = (
                point["conditions"][condition]["model_frames_per_second"] / full
            )
        points.append(point)
    return {
        "complete": True,
        "measured_requests": len(clips) * len(lengths) * 4 * repeats,
        "warmup_requests": len(clips) * len(lengths) * 4 * warmups,
        "points": points,
        "cases": cases,
    }
