"""Budget receipt checks prevent reporting wrong or non-nested interventions."""

import copy
import importlib
from pathlib import Path

import pytest


def sweep_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("run_ntu_deep_sink_budget_sweep")


def receipts():
    def row(budget):
        return {
            "anchors": [
                {
                    "frame": i,
                    "background_total": 178,
                    "retained_background_indices": list(range(budget)),
                }
                for i in range(12)
            ],
            "token_counts": {
                "frame_vision_tokens_kept": [8 + 4 * budget] * 12,
                "language_visual_tokens_kept": 24 + 12 * budget,
            },
        }

    references = {("s", "mesh_only_tokens"): row(0), ("s", "deep4"): row(4)}
    rows = {("s", f"deep{k}"): row(k) for k in (8, 16, 32)}
    return (
        rows,
        references,
        {"groups_per_frame": 180, "ranked_indices": list(range(180))},
    )


def test_budget_audit_rejects_wrong_counts_and_missing_deep4_anchors(monkeypatch):
    audit = sweep_module(monkeypatch).audit_anchor_budgets
    rows, refs, calibration = receipts()
    audit(rows, refs, calibration)
    bad = copy.deepcopy(rows)
    bad["s", "deep8"]["token_counts"]["language_visual_tokens_kept"] -= 1
    with pytest.raises(ValueError, match="Visual token count"):
        audit(bad, refs, calibration)
    bad = copy.deepcopy(rows)
    bad["s", "deep8"]["anchors"][0]["retained_background_indices"] = list(range(1, 9))
    with pytest.raises(ValueError, match="Deep4 anchor"):
        audit(bad, refs, calibration)


def test_budget_audit_rejects_non_nested_larger_budgets(monkeypatch):
    audit = sweep_module(monkeypatch).audit_anchor_budgets
    rows, refs, calibration = receipts()
    rows["s", "deep16"]["anchors"][0]["retained_background_indices"] = list(
        range(4)
    ) + list(range(8, 20))
    with pytest.raises(ValueError, match="not nested"):
        audit(rows, refs, calibration)


def test_budget_audit_rejects_background_counts_inconsistent_with_foreground(
    monkeypatch,
):
    audit = sweep_module(monkeypatch).audit_anchor_budgets
    rows, refs, calibration = receipts()
    rows["s", "deep32"]["anchors"][0]["background_total"] -= 1
    with pytest.raises(ValueError, match="foreground count"):
        audit(rows, refs, calibration)
