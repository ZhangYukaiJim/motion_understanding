"""Import trained SkeletonLLM predictions without relabeling a renderer-only baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_preprocessing/scripts"))
from run_ntu_extensions import atomic_json, file_hash, load_suite, report  # noqa: E402
from run_ntu_rgbd_demo import _load_json, summarize_benchmark  # noqa: E402
from skeletonllm_local_teacher import load_choice  # noqa: E402


def import_predictions(config):
    root = Path(config["output_root"]) / "skeletonllm"
    teacher = load_choice(root)
    model_name = f"SkeletonLLM (Qwen27B teacher: {teacher['model']})" if teacher else "SkeletonLLM (trained InternVL3-8B)"
    if not (root / "stage4/COMPLETED.json").exists():
        raise ValueError(
            "SkeletonLLM requires a completed Stage 4, not released DrAction weights"
        )
    checkpoint = root / "stage4_merged"
    model_config = _load_json(checkpoint / "config.json")
    if not model_config.get("use_skeleton") or model_config.get("use_llm_lora", 0):
        raise ValueError(
            "Evaluation requires merged SkeletonLLM LoRA weights and an embedded renderer"
        )
    manifest_path = Path(config["source_root"]) / "manifest.json"
    manifest = _load_json(manifest_path)
    by_id = {c["sequence_id"]: c for c in manifest["clips"]}
    labels = {label.lower().strip(): label for label in manifest["action_labels"]}
    tsv = root / "predictions.tsv"
    records = []
    seen = set()
    for line in tsv.read_text().splitlines():
        sample_id, response = line.split("\t", 1)
        if sample_id not in by_id or sample_id in seen:
            raise ValueError(f"Unexpected/duplicate prediction ID: {sample_id}")
        seen.add(sample_id)
        clip = by_id[sample_id]
        normalized = response.lower().strip()
        parsed = labels.get(normalized)
        records.append(
            {
                "sequence_id": sample_id,
                "condition": "skeletonllm",
                "action": clip["action"],
                "action_id": clip["action_id"],
                "response": response,
                "parsed_label": parsed,
                "correct": normalized == clip["action"].lower().strip(),
                "upstream_substring_correct": "error" not in normalized
                and clip["action"].lower() in normalized,
                "model_name": model_name,
                "teacher": teacher,
                "profile": "paper_mqa",
                "elapsed_seconds": None,
                "evidence": "",
            }
        )
    output = root / "benchmark"
    output.mkdir(exist_ok=True)
    temporary = output / "predictions.jsonl.part"
    temporary.write_text("".join(json.dumps(record) + "\n" for record in records))
    temporary.replace(output / "predictions.jsonl")
    metrics = summarize_benchmark(
        records, action_labels=manifest["action_labels"], conditions=["skeletonllm"]
    )
    metrics.update(
        expected=len(by_id),
        complete=len(records) == len(by_id),
        upstream_substring_accuracy=sum(
            r["upstream_substring_correct"] for r in records
        )
        / len(records)
        if records
        else None,
        comparison_note="Main score: exact normalized label (paper text). Auxiliary: released scorer's substring rule.",
    )
    atomic_json(output / "summary.json", metrics)
    atomic_json(
        output / "provenance.json",
        {
            "checkpoint": str(checkpoint),
            "model_config_sha256": file_hash(checkpoint / "config.json"),
            "predictions_sha256": file_hash(tsv),
            "manifest_sha256": file_hash(manifest_path),
            "training": _load_json(root / "provenance.json"),
            "teacher": teacher,
        },
    )
    atomic_json(
        root / "status.json",
        {
            "state": "complete" if metrics["complete"] else "partial",
            "stage": "evaluation",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/eval/ntu_rgbd_extensions.yaml"
    )
    args = parser.parse_args()
    config = load_suite(args.config)
    import_predictions(config)
    print(report(config))


if __name__ == "__main__":
    main()
