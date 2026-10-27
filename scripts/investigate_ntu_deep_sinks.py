"""Additional fixed-position sink candidates using the frozen screening engine."""

from __future__ import annotations

import argparse
from pathlib import Path

import investigate_ntu_attention_sinks as engine
from motion_understanding.inference.qwen_mesh_attention_sink import METHODS
from motion_understanding.inference.qwen_mesh_sink_calibration import (
    calibrated_selection,
)
from motion_understanding.utils.mesh_experiment import file_hash


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=("screen", "confirm"), required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    config = engine.read(args.config)
    calibration = config["calibration"]
    if "matched_random_budget" in config:
        METHODS["random_match"] = ("random", config["matched_random_budget"], False)
    for budget in config.get("screen_random_budgets", []):
        METHODS[f"random{budget}"] = ("random", budget, False)
    original_selection = engine.selection_with_anchors
    original_contract = engine.code_contract
    original_language_input = engine.build_selected_language_input
    context = {}
    split = engine.read(Path(config["source_root"]) / "source_reference/manifest.json")
    diagnostic_ids = set(engine.screen_inventory(split["clips"], config)["diagnostic"])

    def select(dense, method, scores=None, *, sequence_id=""):
        context.update(method=method, sequence_id=sequence_id)
        if method.startswith("deep") or method.startswith("late_deep"):
            return calibrated_selection(
                dense, method.removeprefix("late_"), calibration
            )
        return original_selection(dense, method, scores, sequence_id=sequence_id)

    def language_input(model, inputs, features, plan):
        result = original_language_input(model, inputs, features, plan)
        method, seq = context.get("method"), context.get("sequence_id")
        if (
            args.phase == "screen"
            and seq in diagnostic_ids
            and method in ("deep1", "deep4", "late_deep4")
        ):
            prepared, _, keep = result
            with engine.LanguageSinkProbe(
                model, inputs["input_ids"][:, keep], plan.group_mesh[plan.merged_keep]
            ) as probe:
                model(**prepared, use_cache=False, logits_to_keep=1)
            output = (
                Path(config["output_root"])
                / f"screen_worker_{args.worker}/deep_language_diagnostics"
            )
            engine.atomic_json(
                output / f"{seq}__{method}.json",
                {"sequence_id": seq, "condition": method, "rows": probe.rows},
            )
        return result

    def code_contract():
        receipt = original_contract()
        receipt["scripts/investigate_ntu_deep_sinks.py"] = file_hash(Path(__file__))
        receipt["scripts/queue_ntu_attention_sinks.py"] = file_hash(
            Path("scripts/queue_ntu_attention_sinks.py")
        )
        module = Path(
            "src/motion_understanding/inference/qwen_mesh_sink_calibration.py"
        )
        receipt[str(module)] = file_hash(module)
        for filename in config.get("extra_source_files", []):
            receipt[filename] = file_hash(Path(filename))
        return receipt

    engine.selection_with_anchors = select
    engine.build_selected_language_input = language_input
    engine.code_contract = code_contract
    engine.PROTOCOL = {
        **engine.PROTOCOL,
        "calibrated_sinks": "fixed ranking from unmodified vision blocks 17/26 on 24 unlabeled diagnostic clips; keep first configured number of background positions in the frozen ranking, skip mesh-occupied positions; no online attention scoring needed for this selection",
    }
    engine.run(args)
