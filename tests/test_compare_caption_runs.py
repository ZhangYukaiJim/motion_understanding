from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS_ROOT = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from compare_caption_runs import compare_runs


def _record(sample_id: str, take: str, score: float) -> dict:
    return {
        "sample_id": sample_id,
        "sequence_id": take,
        "mode": "native",
        "metrics": {"rouge_l": score},
    }


def test_compare_caption_runs_reports_paired_delta_and_cluster_ci():
    baseline = {
        "a": _record("a", "take1", 0.1),
        "b": _record("b", "take1", 0.2),
        "c": _record("c", "take2", 0.3),
    }
    candidate = {
        "a": _record("a", "take1", 0.2),
        "b": _record("b", "take1", 0.2),
        "c": _record("c", "take2", 0.5),
    }

    result = compare_runs(baseline, candidate, bootstrap_samples=100, seed=7)

    metric = result["metrics"]["rouge_l"]
    assert result["num_samples"] == 3
    assert result["num_take_clusters"] == 2
    assert metric["mean_delta"] == pytest.approx(0.1)
    assert metric["candidate_win_fraction"] == pytest.approx(2 / 3)
    assert len(metric["cluster_bootstrap_95_ci"]) == 2


def test_compare_caption_runs_rejects_sample_mismatch():
    with pytest.raises(ValueError, match="identical sample IDs"):
        compare_runs(
            {"a": _record("a", "take1", 0.1)},
            {"b": _record("b", "take1", 0.2)},
            bootstrap_samples=0,
            seed=7,
        )
