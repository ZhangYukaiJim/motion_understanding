"""Read-only audit and provenance for the published two-GPU baseline costs."""

from __future__ import annotations

from copy import deepcopy
import csv
import io
import json
from pathlib import Path

from motion_understanding.inference.ntu_mesh_tome_evaluation import (
    audit_performance,
    historical_performance_records,
    validate_historical_performance_contract,
)
from motion_understanding.inference.qwen_mesh_token_conditions import CONDITIONS
from motion_understanding.utils.mesh_experiment import file_hash


def read(path):
    return json.loads(Path(path).read_text())


def audit_reference(config):
    root = Path(config["historical_performance_root"])
    pilot = Path(config["pilot_root"])
    contract = read(root / "contract.json")
    if read(root / "status.json")["state"] != "complete":
        raise ValueError("Historical performance is incomplete")
    if not read(root / "summary.json")["complete"]:
        raise ValueError("Historical performance summary is incomplete")
    if contract["source_contract_sha256"] != file_hash(pilot / "source_contract.json"):
        raise ValueError("Historical performance input contract differs")
    if contract["quality_contract_sha256"] != file_hash(
        pilot / "paired_direct_v2/contract.json"
    ):
        raise ValueError("Historical performance generation contract differs")
    inputs = {
        str(root / name): file_hash(root / name)
        for name in (
            "contract.json",
            "summary.json",
            "status.json",
            "validation.json",
            "measurements.jsonl",
        )
    }
    for source, digest in contract["code_sha256"].items():
        saved = root / "code_snapshots" / Path(source).name
        if file_hash(saved) != digest:
            raise ValueError(f"Historical executable snapshot changed: {saved}")
        inputs[str(saved)] = digest
        # Token selection, preprocessing and FLOP arithmetic remain unchanged.
        if Path(source).name != "benchmark_ntu_mesh_token_conditions.py":
            relative = (
                Path("src") / source.split("/src/", 1)[1]
                if "/src/" in source
                else Path("scripts") / Path(source).name
            )
            current = Path(__file__).resolve().parents[1] / relative
            if file_hash(current) != digest:
                raise ValueError(
                    f"Baseline helper differs from historical code: {source}"
                )
    rows = historical_performance_records(
        list(map(json.loads, (root / "measurements.jsonl").read_text().splitlines())),
        config["warmups"],
    )
    clip_ids = [c["sequence_id"] for c in read(pilot / "source_contract.json")["clips"]]
    audit_performance(
        rows,
        clip_ids,
        CONDITIONS,
        config["warmups"],
        config["repeats"],
        ("fixed_64", "direct_eos"),
    )
    for row in rows:
        if (
            len(row["peak_allocated_gib_per_gpu"]) != 2
            or len(row["peak_reserved_gib_per_gpu"]) != 2
        ):
            raise ValueError("Historical memory convention differs")
    from benchmark_ntu_mesh_token_conditions import summarize

    saved_summary = read(root / "summary.json")
    reproduced = summarize(rows, saved_summary["model_resident_gib_per_gpu"])
    if reproduced["modes"] != saved_summary["modes"]:
        raise ValueError(
            "Historical summary differs from its original raw measurements"
        )
    return {
        "root": str(root),
        "inputs": inputs,
        "records": len(rows),
        "conditions": list(CONDITIONS),
        "clips": clip_ids,
        "repeat_normalization": "warmup -2/-1 -> 0/1; missing FLOP repeat -> 0; original records preserved",
    }


def validate_reference(config, current_contract, hardware_csv):
    root = Path(config["historical_performance_root"])
    previous = read(root / "contract.json")
    validate_historical_performance_contract(previous, current_contract)

    def hardware(value):
        return [
            {k.strip(): v.strip() for k, v in r.items()}
            for r in csv.DictReader(io.StringIO(value))
        ]

    old, new = hardware(previous["hardware_before"]), hardware(hardware_csv)
    keys = (
        "index",
        "name",
        "uuid",
        "memory.total [MiB]",
        "power.limit [W]",
    )
    if (
        len(old) != 2
        or len(new) != 2
        or any(a[k] != b[k] for a, b in zip(old, new) for k in keys)
    ):
        raise ValueError("Historical GPU hardware/power settings differ")
    expected_driver = config.get("expected_driver_version", old[0]["driver_version"])
    if any(row["driver_version"] != expected_driver for row in new):
        raise ValueError("Current driver differs from the pinned trial version")
    return {
        "gpu_hardware_and_power_match": True,
        "historical_driver_versions": [row["driver_version"] for row in old],
        "current_driver_versions": [row["driver_version"] for row in new],
        "driver_versions_match": all(
            a["driver_version"] == b["driver_version"] for a, b in zip(old, new)
        ),
        "scope": "matched model/workload/hardware; historical baselines and fresh ToMe from separate sessions; driver differences are recorded, not controlled away",
    }


def combine_performance(config, fresh):
    """Keep reference medians and their origin explicit; no baseline inference."""
    root = Path(config["historical_performance_root"])
    reference = read(root / "summary.json")
    result = deepcopy(fresh)
    for mode, current in result["modes"].items():
        old = reference["modes"][mode]
        if set(old["conditions"]) & set(current["conditions"]):
            raise ValueError(
                "Fresh performance unexpectedly includes baseline conditions"
            )
        current["conditions"] = {**old["conditions"], **current["conditions"]}
        current["clips"] = [*old["clips"], *current["clips"]]
        full = current["conditions"]["full"]
        current["comparison"] = {
            condition: {
                "flops_removed_fraction": 1 - value["mean_flops"] / full["mean_flops"],
                "model_throughput_ratio": value["model_videos_per_second"]
                / full["model_videos_per_second"],
                "peak_allocated_removed_fraction": 1
                - value["mean_sum_per_gpu_peak_allocated_gib"]
                / full["mean_sum_per_gpu_peak_allocated_gib"],
            }
            for condition, value in current["conditions"].items()
            if condition != "full"
        }
    result["historical_reference"] = {
        "root": str(root),
        "summary_sha256": file_hash(root / "summary.json"),
        "measurements_sha256": file_hash(root / "measurements.jsonl"),
        "model_resident_gib_per_gpu": reference["model_resident_gib_per_gpu"],
        "conditions": list(CONDITIONS),
        "scope": "historical baselines plus fresh ToMe; matched protocol across sessions, not a fresh interleaved baseline repeat",
    }
    return result
