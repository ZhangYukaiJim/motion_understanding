"""Describe larger anchor budgets on frozen native calibration maps, without inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


def main(args):
    spec = json.loads(args.config.read_text())
    prior = Path(spec["prior_root"])
    calibration_path = prior / "deep_sink_calibration.json"
    if file_hash(calibration_path) != spec["calibration_sha256"]:
        raise ValueError("Frozen calibration changed")
    calibration = json.loads(calibration_path.read_text())
    order = torch.tensor(calibration["ranked_indices"])
    groups = calibration["groups_per_frame"]
    layers = (0, 8, 17, 26)
    budgets = (0, 4, 8, 16, 32)
    values = {(layer, budget): [] for layer in layers for budget in budgets}
    nonblank = 0
    for name, digest in calibration["source_maps_sha256"].items():
        path = Path(name)
        if file_hash(path) != digest:
            raise ValueError("Frozen native attention map changed")
        native = torch.load(path, map_location="cpu", weights_only=True)
        for frame, foreground in enumerate(native["group_mesh"].split(groups)):
            if not foreground.any():
                continue
            nonblank += 1
            bg = ~foreground
            ranked = order[bg[order]]
            for layer in layers:
                scores = native["scores"][layer][frame * groups : (frame + 1) * groups]
                torch.testing.assert_close(
                    scores.sum(), torch.tensor(1.0), rtol=0, atol=2e-6
                )
                for budget in budgets:
                    k = min(budget, len(ranked))
                    values[layer, budget].append(
                        {
                            "retained_native_mass": float(scores[ranked[:k]].sum()),
                            "equal_count_random_expected_mass": float(scores[bg].sum())
                            * k
                            / int(bg.sum()),
                            "uniform_all_group_mass": k / groups,
                        }
                    )
    result = {
        "scope": "Descriptive native full-input attention on the same 24 calibration clips; mesh-group queries only, not altered post-pruning attention, accuracy or performance.",
        "calibration_sha256": spec["calibration_sha256"],
        "source_maps_sha256": calibration["source_maps_sha256"],
        "script_sha256": file_hash(Path(__file__)),
        "nonblank_frames": nonblank,
        "layers": {
            str(layer): {
                str(budget): {
                    key: float(np.mean([v[key] for v in values[layer, budget]]))
                    for key in values[layer, budget][0]
                }
                for budget in budgets
            }
            for layer in layers
        },
    }
    original = json.loads(
        (prior / "confirmation_focused_v1/report/summary.json").read_text()
    )
    for layer in layers:
        expected = original["attention_diagnostics"]["vision"][str(layer)][
            "calibrated_deep4_mass"
        ]
        if not np.isclose(
            result["layers"][str(layer)]["4"]["retained_native_mass"],
            expected,
            rtol=0,
            atol=2e-7,
        ):
            raise ValueError(
                "Deep4 native mass differs from the completed investigation"
            )
    output = Path(spec["output_root"]) / "native_attention_budget_audit.json"
    atomic_json(output, result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "source_maps_sha256"}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args())
