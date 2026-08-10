from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare two paired caption-evaluation JSONL runs.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def load_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.expanduser().resolve().read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        sample_id = str(payload["sample_id"])
        if sample_id in records:
            raise ValueError(f"Duplicate sample_id {sample_id!r} in {path} line {line_number}")
        records[sample_id] = payload
    return records


def take_id(record: dict[str, Any]) -> str:
    return str(record["sequence_id"])


def compare_runs(
    baseline: dict[str, dict[str, Any]],
    candidate: dict[str, dict[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    baseline_ids = set(baseline)
    candidate_ids = set(candidate)
    if baseline_ids != candidate_ids:
        raise ValueError(
            "Caption runs must contain identical sample IDs: "
            f"baseline_only={len(baseline_ids - candidate_ids)}, candidate_only={len(candidate_ids - baseline_ids)}"
        )
    sample_ids = sorted(baseline_ids)
    metric_names = sorted(
        set.intersection(
            *(set(record.get("metrics", {})) for record in baseline.values()),
            *(set(record.get("metrics", {})) for record in candidate.values()),
        )
    )
    if not metric_names:
        raise ValueError("Caption runs share no metric keys")
    clusters: dict[str, list[str]] = defaultdict(list)
    for sample_id in sample_ids:
        if take_id(baseline[sample_id]) != take_id(candidate[sample_id]):
            raise ValueError(f"Take mismatch for sample {sample_id}")
        clusters[take_id(baseline[sample_id])].append(sample_id)
    rng = np.random.default_rng(seed)
    cluster_ids = sorted(clusters)
    metrics: dict[str, Any] = {}
    for metric_name in metric_names:
        baseline_values = np.asarray(
            [float(baseline[sample_id]["metrics"][metric_name]) for sample_id in sample_ids],
            dtype=np.float64,
        )
        candidate_values = np.asarray(
            [float(candidate[sample_id]["metrics"][metric_name]) for sample_id in sample_ids],
            dtype=np.float64,
        )
        deltas = candidate_values - baseline_values
        bootstrap_means = []
        if bootstrap_samples > 0 and cluster_ids:
            for _ in range(bootstrap_samples):
                sampled_clusters = rng.choice(cluster_ids, size=len(cluster_ids), replace=True)
                sampled_ids = [sample_id for cluster in sampled_clusters for sample_id in clusters[str(cluster)]]
                bootstrap_means.append(
                    mean(
                        float(candidate[sample_id]["metrics"][metric_name])
                        - float(baseline[sample_id]["metrics"][metric_name])
                        for sample_id in sampled_ids
                    )
                )
        confidence_interval = None
        if bootstrap_means:
            confidence_interval = [
                float(np.percentile(bootstrap_means, 2.5)),
                float(np.percentile(bootstrap_means, 97.5)),
            ]
        metrics[metric_name] = {
            "baseline_mean": float(baseline_values.mean()),
            "candidate_mean": float(candidate_values.mean()),
            "mean_delta": float(deltas.mean()),
            "median_delta": float(median(deltas.tolist())),
            "candidate_win_fraction": float(np.mean(deltas > 0)),
            "tie_fraction": float(np.mean(deltas == 0)),
            "cluster_bootstrap_95_ci": confidence_interval,
        }
    return {
        "num_samples": len(sample_ids),
        "num_take_clusters": len(cluster_ids),
        "metric_names": metric_names,
        "metrics": metrics,
        "baseline_modes": sorted({str(record.get("mode")) for record in baseline.values()}),
        "candidate_modes": sorted({str(record.get("mode")) for record in candidate.values()}),
    }


def main() -> None:
    args = build_parser().parse_args()
    payload = compare_runs(
        load_records(args.baseline),
        load_records(args.candidate),
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    args.output.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.expanduser().resolve().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
