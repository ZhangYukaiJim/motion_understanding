"""Matched fresh four-condition throughput at 4/8/12/24/48/96 input images."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import fcntl
import gc
import io
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from benchmark_ntu_mesh_deep32_comparison import (
    PILOT,
    TOME,
    ComparisonAdapter,
    check_model,
    exclusive_gpus,
    freeze_sources,
    gpu_snapshot,
    idle,
    images_for_clip,
    load_checkpoint,
    read,
    request,
    sync,
)
from benchmark_ntu_mesh_token_lengths import native_parity
from motion_understanding.inference.qwen_mesh_four_condition_lengths import (
    CONDITIONS,
    summarize,
)
from motion_understanding.inference.qwen_mesh_length_benchmark import (
    frame_indices,
    workload_hash,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from run_ntu_mesh_tome import zero_parity


REFERENCE = Path("/data/shared/ntu_mesh_deep32_comparison_20261028/fixed64_v1")
LENGTH_REFERENCE = Path("/data/shared/ntu_mesh_token_length_20261012/run_v2")


def completed_case_records(records, contract):
    """Reuse whole matched cases only; restart an interrupted case with warmups."""
    counts = Counter((r["sequence_id"], r["number_of_frames"]) for r in records)
    expected = 4 * (contract["warmups"] + contract["repeats"])
    complete, selected = set(), []
    for (seq, n), count in counts.items():
        if count > expected:
            raise ValueError("Duplicate resumed case coverage")
        if count == expected:
            rows = [
                r
                for r in records
                if (r["sequence_id"], r["number_of_frames"]) == (seq, n)
            ]
            summarize(rows, {**contract, "sequence_ids": [seq], "frame_counts": [n]})
            complete.add((seq, n))
            selected.extend(rows)
    return complete, selected


def import_completed_run(root, contract, output):
    previous = read(root / "contract.json")
    for key in (
        "model",
        "runtime",
        "prompt_sha256",
        "calibration_sha256",
        "frame_counts",
        "sequence_ids",
        "workloads",
        "warmups",
        "repeats",
        "reference_12",
        "vision_depth",
    ):
        if previous[key] != json.loads(json.dumps(contract[key])):
            raise ValueError(f"Resumed experiment differs in {key}")

    def hardware(value):
        return [
            {k.strip(): v.strip() for k, v in row.items()}
            for row in csv.DictReader(io.StringIO(value))
        ]

    old_hardware, new_hardware = (
        hardware(previous["hardware_before"]),
        hardware(contract["hardware_before"]),
    )
    hardware_keys = (
        "index",
        "name",
        "uuid",
        "driver_version",
        "memory.total [MiB]",
        "power.limit [W]",
    )
    if len(old_hardware) != len(new_hardware) or any(
        old[key] != new[key]
        for old, new in zip(old_hardware, new_hardware)
        for key in hardware_keys
    ):
        raise ValueError(
            "GPU hardware, driver or power settings changed across restart"
        )
    repo = Path(__file__).resolve().parents[1]
    for path, digest in read(root / "source_receipts.json").items():
        snapshot = root / "source_snapshot" / Path(path).relative_to(repo)
        if file_hash(snapshot) != digest:
            raise ValueError(f"Original execution snapshot changed: {snapshot}")
        # The runner adds import/wait orchestration. Inference and audit helpers
        # must remain byte-identical to the original measurement period.
        if (
            Path(path).resolve() != Path(__file__).resolve()
            and file_hash(Path(path)) != digest
        ):
            raise ValueError(f"Inference/audit helper changed across restart: {path}")
    old_rows = [
        json.loads(line)
        for line in (root / "measurements.jsonl").read_text().splitlines()
    ]
    complete, selected = completed_case_records(old_rows, previous)
    shutil.copytree(root / "source_snapshot", output / "imported_source_snapshot")
    provenance = {
        "root": str(root),
        "complete_cases": len(complete),
        "imported_requests": len(selected),
        "discarded_partial_requests": len(old_rows) - len(selected),
        "source_receipts": read(root / "source_receipts.json"),
        "files": {
            str(p): file_hash(p)
            for p in (
                root / "contract.json",
                root / "measurements.jsonl",
                root / "source_receipts.json",
                root / "parity.json",
                root / "tome_native_parity.json",
                root / "status.json",
            )
        },
        "rule": "keep complete four-condition cases; rerun every condition and warmup for interrupted/incomplete cases; external GPU work preserved",
    }
    atomic_json(output / "imported_run.json", provenance)
    for row in selected:
        row["measurement_origin"] = str(root)
    return complete, selected, provenance


def verify_references():
    receipt = read(REFERENCE / "validation.json")
    if (
        receipt["state"] != "complete"
        or file_hash(REFERENCE / "measurements.jsonl") != receipt["measurements_sha256"]
    ):
        raise ValueError("Completed four-condition reference changed")
    refs = {}
    for line in (REFERENCE / "measurements.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["kind"] == "measured":
            refs.setdefault(row["sequence_id"], {})[row["condition"]] = row
    historical = read(LENGTH_REFERENCE / "contract.json")
    validation = read(LENGTH_REFERENCE / "figures/validation.json")
    if (
        file_hash(LENGTH_REFERENCE / "measurements.jsonl")
        != validation["measurements_sha256"]
        or file_hash(LENGTH_REFERENCE / "contract.json")
        != validation["contract_sha256"]
    ):
        raise ValueError("Historical length-sweep reference changed")
    return refs, historical


@torch.inference_mode()
def run(args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as backend

    if args.warmups < 1 or args.repeats < 3:
        raise ValueError("Require warmups and at least three measured repeats")
    args.output.mkdir(parents=True, exist_ok=False)
    locks = []
    for gpu in (0, 1):
        lock = (TOME.parent / f"gpu_{gpu}.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    if not idle([0, 1]):
        if not args.wait:
            raise RuntimeError("Preserve external work; both GPUs must be idle")
        while True:
            if idle([0, 1]):
                time.sleep(10)
                if idle([0, 1]):
                    break
            atomic_json(args.output / "status.json", {"state": "waiting_for_idle_gpus"})
            print(
                "Waiting for both GPUs to be idle; external work is preserved",
                flush=True,
            )
            time.sleep(15)
    refs, old_length_contract = verify_references()
    source = read(PILOT / "source_contract.json")
    old_contract = read(REFERENCE / "contract.json")
    runtime = {
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "backend_source_sha256": file_hash(backend.__file__),
        "backend_fast_kernels": {
            name: getattr(backend, name) is not None
            for name in old_contract["runtime"]["backend_fast_kernels"]
        },
    }
    if runtime != old_contract["runtime"]:
        raise ValueError("Pinned inference runtime changed")
    calibration_file = Path(
        "/data/shared/ntu_mesh_attention_sink_20261021/run_v3/deep_sink_calibration.json"
    )
    if file_hash(calibration_file) != old_contract["calibration_sha256"]:
        raise ValueError("Frozen calibration changed")
    adapter = ComparisonAdapter(read(calibration_file))
    frames = [4, 8, 12, 24, 48, 96]
    images, workloads = {}, {}
    for clip in source["clips"]:
        seq = clip["sequence_id"]
        originals, hashes = images_for_clip(PILOT, clip)
        if hashes != refs[seq]["full"]["frame_hashes"]:
            raise ValueError("Historical source frame hashes differ")
        images[seq], workloads[seq] = originals, {}
        for n in frames:
            workload = deepcopy(old_length_contract["workloads"][seq][str(n)])
            indices = frame_indices(n)
            if workload["source_sample_indices"] != indices:
                raise ValueError("Historical repetition/sampling changed")
            for path, digest in zip(
                workload["ordered_frame_files"],
                workload["ordered_frame_sha256"],
                strict=True,
            ):
                if hashes.get(path) != digest:
                    raise ValueError(
                        "Length workload differs from original frame hashes"
                    )
            workloads[seq][str(n)] = workload
    contract = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "conditions": CONDITIONS,
        "model": old_contract["model"],
        "runtime": runtime,
        "prompt": source["direct_contract"]["prompt"],
        "prompt_sha256": old_contract["prompt_sha256"],
        "calibration_sha256": file_hash(calibration_file),
        "frame_counts": frames,
        "sequence_ids": list(images),
        "workloads": workloads,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "reference_12": refs,
        "vision_depth": 27,
        "reference_receipts": {
            str(p): file_hash(p)
            for p in (
                PILOT / "source_contract.json",
                REFERENCE / "contract.json",
                REFERENCE / "validation.json",
                REFERENCE / "measurements.jsonl",
                LENGTH_REFERENCE / "contract.json",
                LENGTH_REFERENCE / "measurements.jsonl",
                calibration_file,
            )
        },
        "hardware_before": gpu_snapshot(),
        "protocol": {
            "batch_size": 1,
            "output_tokens": 64,
            "cached_decode_steps": 63,
            "conditions": "all four freshly measured in one session; no historical timing reuse",
            "aggregation": "median of five repeats per clip, then mean of five clip medians; frames/s=N/mean latency; videos/s=1/mean latency",
            "input": "twelve source images; 4/8 endpoint subsamples; 24/48/96 adjacent ordered equal repetitions; native separate-image path",
            "timing": "model time includes selection/vision/pack/prefill/decode; excludes CPU crop/processor/H2D; inclusive times saved separately; disk/decode excluded",
            "order": "seed 0 shuffled cases; shuffled initial four-condition order, rotated each iteration",
            "memory": "independent per-GPU allocated peaks including weights; per-clip maximum over repeats; maximum clip sum is not simultaneous total",
            "scope": "controlled length benchmark, not natural long videos or accuracy; no FLOP profiling",
        },
    }
    atomic_json(args.output / "contract.json", contract)
    completed_cases, imported_rows = set(), []
    if args.resume_from:
        completed_cases, imported_rows, imported_provenance = import_completed_run(
            args.resume_from, contract, args.output
        )
        contract["imported_run"] = {
            "receipt": str(args.output / "imported_run.json"),
            "sha256": file_hash(args.output / "imported_run.json"),
        }
        contract["reference_receipts"].update(imported_provenance["files"])
        contract["protocol"]["conditions"] = (
            "all four freshly measured within each matched case; complete cases imported from the same experiment before external-GPU interruption; no historical timing reuse"
        )
        atomic_json(args.output / "contract.json", contract)
        with (args.output / "measurements.jsonl").open("w") as handle:
            for row in imported_rows:
                handle.write(json.dumps(row) + "\n")
        print(
            f"Imported {len(imported_rows)} requests from {len(completed_cases)} whole cases; partial cases will restart",
            flush=True,
        )
    receipts = freeze_sources(args.output)
    atomic_json(args.output / "status.json", {"state": "loading"})
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_model(args.model, source["hf_model_manifest"])
    print("Checkpoint, sources and runtime verified", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    if not all(
        np.array_equal(value, [0.5] * 3)
        for value in (
            processor.image_processor.image_mean,
            processor.image_processor.image_std,
        )
    ):
        raise ValueError("Processor normalization differs")
    placement = {
        key: int(value) if str(value).isdigit() else value
        for key, value in contract["model"]["device_map"].items()
    }
    model, loading = load_checkpoint(
        Qwen3_5ForConditionalGeneration, args.model, placement
    )
    atomic_json(args.output / "loading.json", loading)
    sync()
    if len(model.model.visual.blocks) != contract["vision_depth"]:
        raise ValueError("Vision architecture changed")
    gc.collect()
    for gpu in (0, 1):
        with torch.cuda.device(gpu):
            torch.cuda.empty_cache()
    atomic_json(
        args.output / "resident.json",
        [torch.cuda.memory_allocated(gpu) / 2**30 for gpu in (0, 1)],
    )
    first = contract["sequence_ids"][0]
    parity = []
    for n in (4, 12, 96):
        print(f"Native fixed64 parity: {n} frames", flush=True)
        expanded = [images[first][i] for i in frame_indices(n)]
        result = native_parity(model, processor, expanded, contract["prompt"])
        if result["prefill_logits_max_abs_error"] != 0:
            raise ValueError("Native all-keep logits are not exact")
        parity.append(result)
        atomic_json(args.output / "parity.json", parity)
    print("Real zero-merge/custom-attention/K-metric gate", flush=True)
    atomic_json(
        args.output / "tome_native_parity.json",
        zero_parity(
            model,
            processor,
            [images[first][i] for i in frame_indices(4)],
            contract["prompt"],
            None,
        ),
    )
    preflight = []
    for condition in CONDITIONS:
        print(f"Longest-input preflight: {condition}", flush=True)
        row = request(
            model,
            processor,
            [images[first][i] for i in frame_indices(96)],
            contract["prompt"],
            condition,
            mode="fixed_64",
            budget=64,
            adapter=adapter,
        )
        if condition == "deep32":
            row["anchors"] = deepcopy(adapter.anchors)
        preflight.append(row)
        gc.collect()
    atomic_json(args.output / "preflight.json", preflight)
    records, identities = list(imported_rows), {}
    jobs = [(seq, n) for seq in contract["sequence_ids"] for n in frames]
    rng = random.Random(0)
    rng.shuffle(jobs)
    # Include historical full fixed64 outputs as an untimed reproducibility check.
    historical_ids = {}
    for line in (LENGTH_REFERENCE / "measurements.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["condition"] == "full":
            historical_ids[row["sequence_id"], row["number_of_frames"]] = row[
                "generated_ids"
            ]
    for job, (seq, n) in enumerate(jobs):
        expanded = [images[seq][i] for i in frame_indices(n)]
        print(f"Case {job + 1}/30: {seq}, {n} frames", flush=True)
        initial = list(CONDITIONS)
        rng.shuffle(initial)
        if (seq, n) in completed_cases:
            print("  imported complete matched case", flush=True)
            continue
        for iteration in range(args.warmups + args.repeats):
            rotate = iteration % 4
            order = initial[rotate:] + initial[:rotate]
            for position, condition in enumerate(order):
                exclusive_gpus()
                gc.collect()
                row = request(
                    model,
                    processor,
                    expanded,
                    contract["prompt"],
                    condition,
                    mode="fixed_64",
                    budget=64,
                    adapter=adapter,
                )
                # This monitoring call is outside the request's timed interval.
                # Do not save a request if another process appeared mid-call.
                exclusive_gpus()
                if condition == "deep32":
                    row["anchors"] = deepcopy(adapter.anchors)
                if (
                    condition == "full"
                    and row["generated_ids"] != historical_ids[seq, n]
                ):
                    raise ValueError("Historical full fixed64 IDs differ")
                if (
                    n == 12
                    and row["generated_ids"] != refs[seq][condition]["generated_ids"]
                ):
                    raise ValueError("Previous four-condition fixed64 IDs differ")
                key = seq, n, condition
                identity = (
                    row["generated_ids"],
                    row["token_counts"],
                    row.get("anchors"),
                    row["crop_metadata"],
                )
                if identities.setdefault(key, identity) != identity:
                    raise ValueError("Repeated IDs or token selection changed")
                row.update(
                    sequence_id=seq,
                    number_of_frames=n,
                    workload_sha256=workload_hash(workloads[seq][str(n)]),
                    repeat=iteration - args.warmups,
                    kind="warmup" if iteration < args.warmups else "measured",
                    order=position,
                )
                with (args.output / "measurements.jsonl").open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                records.append(row)
            atomic_json(
                args.output / "status.json",
                {
                    "state": "running",
                    "completed_cases": job,
                    "total_cases": 30,
                    "current_frames": n,
                    "requests_saved": len(records),
                },
            )
        for condition in CONDITIONS:
            times = [
                r["times_seconds"]["model_total"]
                for r in records
                if (r["sequence_id"], r["number_of_frames"], r["condition"], r["kind"])
                == (seq, n, condition, "measured")
            ]
            print(
                f"  {condition}: {n / float(np.median(times)):.3f} frames/s", flush=True
            )
        atomic_json(
            args.output / "status.json",
            {
                "state": "running",
                "completed_cases": job + 1,
                "total_cases": 30,
                "requests_saved": len(records),
            },
        )
    # Reload canonical JSON so crop tuples have the same representation as the
    # immutable reference; the renderer later audits these exact saved rows.
    records = [
        json.loads(line)
        for line in (args.output / "measurements.jsonl").read_text().splitlines()
    ]
    result = summarize(records, contract)
    for path, digest in {**receipts, **contract["reference_receipts"]}.items():
        if file_hash(Path(path)) != digest:
            raise ValueError(f"Frozen source/reference changed: {path}")
    atomic_json(args.output / "summary.json", result)
    atomic_json(
        args.output / "validation.json",
        {
            "state": "complete",
            "unique_complete_coverage": True,
            "original_ordered_frame_hashes_exact": True,
            "repetition_and_crop_grids_exact": True,
            "deep32_frozen_anchors_exact": True,
            "native_feature_logit_fixed64_parity": True,
            "tome_zero_merge_custom_attention_parity": True,
            "historical_full_fixed64_ids_exact": True,
            "all_conditions_12_frame_ids_match_previous": True,
            "repeated_ids_exact": True,
            "frozen_sources_and_references_unchanged": True,
            "measurements_sha256": file_hash(args.output / "measurements.jsonl"),
            "contract_sha256": file_hash(args.output / "contract.json"),
            "hardware_after": gpu_snapshot(),
        },
    )
    atomic_json(
        args.output / "status.json",
        {
            "state": "complete",
            "completed_cases": len(jobs),
            "measured_requests": result["measured_requests"],
            "warmup_requests": result["warmup_requests"],
        },
    )
    for originals in images.values():
        for image in originals:
            image.close()
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, default=Path("/data/shared/models/Qwen3.5-9B")
    )
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for both GPUs without interfering with other jobs",
    )
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        if args.output.exists():
            atomic_json(args.output / "failure.json", {"error": repr(error)})
            atomic_json(
                args.output / "status.json", {"state": "failed", "error": repr(error)}
            )
        raise
