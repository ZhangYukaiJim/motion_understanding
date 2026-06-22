from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any


def split_video_records(
    video_records: Sequence[dict[str, Any]],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    if not video_records:
        raise ValueError("No video records available for splitting")
    total_ratio = float(train_ratio + val_ratio + test_ratio)
    if total_ratio <= 0:
        raise ValueError("train_ratio + val_ratio + test_ratio must be positive")

    normalized = [train_ratio / total_ratio, val_ratio / total_ratio, test_ratio / total_ratio]
    shuffled = list(video_records)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    raw_counts = [ratio * count for ratio in normalized]
    split_counts = [int(value) for value in raw_counts]
    remainder = count - sum(split_counts)
    order = sorted(range(3), key=lambda idx: raw_counts[idx] - split_counts[idx], reverse=True)
    for idx in order[:remainder]:
        split_counts[idx] += 1

    if count >= 3:
        for idx, ratio in enumerate(normalized):
            if ratio > 0 and split_counts[idx] == 0:
                donor = max(range(3), key=lambda donor_idx: split_counts[donor_idx])
                if split_counts[donor] <= 1:
                    break
                split_counts[donor] -= 1
                split_counts[idx] += 1

    train_end = split_counts[0]
    val_end = train_end + split_counts[1]
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def split_manifest_video_records(
    video_records: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    if not video_records:
        raise ValueError("No video records available for splitting")

    splits = {"train": [], "val": [], "test": []}
    for record in video_records:
        split = record.get("split")
        if split not in splits:
            raise ValueError(
                "Manifest split strategy requires every video record to define split as one of "
                f"'train', 'val', or 'test'. Got {split!r} for record {record.get('video_id')!r}."
            )
        splits[str(split)].append(record)
    return splits
