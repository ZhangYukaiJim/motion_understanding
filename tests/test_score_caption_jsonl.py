from __future__ import annotations

import sys
from pathlib import Path

import pytest


SCRIPTS_ROOT = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from score_caption_jsonl import score_records


def test_score_records_replaces_metrics_in_batches(monkeypatch: pytest.MonkeyPatch):
    calls = []

    class Computer:
        def __init__(self, _config) -> None:
            pass

        def compute_batch(self, *, responses, references):
            calls.append((list(responses), list(references)))
            return [type("Bundle", (), {"values": {"rouge_l": float(index)}}) for index in range(len(responses))]

    monkeypatch.setattr("score_caption_jsonl.BatchedCaptionMetricComputer", Computer)
    records = [
        {"sample_id": str(index), "response": f"r{index}", "references": [f"x{index}"], "metrics": {"old": 1.0}}
        for index in range(5)
    ]

    scored = score_records(
        records,
        metrics=("rouge_l",),
        batch_size=2,
        bertscore_model_name="stub",
        device="cpu",
        normalize=True,
        normalization="caption_v1",
    )

    assert [len(call[0]) for call in calls] == [2, 2, 1]
    assert all("old" not in record["metrics"] for record in scored)
