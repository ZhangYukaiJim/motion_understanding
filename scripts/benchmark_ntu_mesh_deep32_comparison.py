"""Fresh fixed-64 cost measurements for Full, Deep32, ToMe r=4 and Crop."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import gc
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import torch

from benchmark_ntu_mesh_token_conditions import gpu_snapshot, request, summarize, sync
from evaluate_ntu_mesh_token_conditions import process_images
from motion_understanding.inference.ntu_mesh_tome_evaluation import (
    audit_performance,
    validate_tome_counts,
)
from motion_understanding.inference.qwen_mesh_sink_calibration import (
    calibrated_selection,
)
from motion_understanding.inference.qwen_mesh_token_conditions import prepare_condition
from motion_understanding.inference.qwen_mesh_tome import ToMeAdapter, tome_flop_mapping
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from run_ntu_mesh_token_drop import check_model, images_for_clip
from run_ntu_mesh_tome import idle, load_checkpoint, zero_parity


REPO = Path(__file__).resolve().parents[1]
CONDITIONS = ("full", "deep32", "tome_r4", "cropped_input")
PILOT = Path("/data/shared/mesh_token_drop_20261010")
TOME = Path("/data/shared/ntu_mesh_tome_20261015/two_gpu_tome_only_v2")
DEEP = Path("/data/shared/ntu_mesh_attention_sink_20261022/deep_budget_v1")


def read(path):
    return json.loads(Path(path).read_text())


class ComparisonAdapter(ToMeAdapter):
    def __init__(self, calibration):
        self.calibration = calibration
        self.anchors = []

    def prepare(self, vision, pixels, grid, condition):
        self.anchors = []
        if condition == "deep32":
            dense = prepare_condition(vision, pixels, grid, "full")
            plan, _, self.anchors = calibrated_selection(
                dense, condition, self.calibration
            )
            return plan
        return super().prepare(vision, pixels, grid, condition)


def exclusive_gpus():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    if any(int(row.strip()) != os.getpid() for row in rows if row.strip()):
        raise RuntimeError("Another GPU process appeared; preserve external work")


def freeze_sources(output):
    paths = {Path(__file__).resolve(), REPO / "pyproject.toml", REPO / "uv.lock"}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and any(
                path.is_relative_to(REPO / part) for part in ("src", "scripts")
            ):
                paths.add(path)
    receipts = {}
    for path in sorted(paths):
        dest = output / "source_snapshot" / path.relative_to(REPO)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        receipts[str(path)] = file_hash(path)
    atomic_json(output / "source_receipts.json", receipts)
    return receipts


def prior_ids(clip_ids):
    ids = {}
    for line in (TOME / "performance/measurements.jsonl").open():
        row = json.loads(line)
        if row["mode"] == "fixed_64" and row["kind"] == "measured":
            ids[row["sequence_id"], row["condition"]] = row["generated_ids"]
    # Baseline fixed-64 IDs are in their own original performance session.
    for line in (PILOT / "four_condition_performance_v1/measurements.jsonl").open():
        row = json.loads(line)
        if row["mode"] == "fixed_64" and row["kind"] == "measured":
            ids[row["sequence_id"], row["condition"]] = row["generated_ids"]
    responses = {}
    for seq in clip_ids:
        matches = [
            folder / "records" / f"{seq}__deep32.json"
            for phase in ("screen", "confirm")
            for worker in range(2)
            if (folder := DEEP / f"{phase}_worker_{worker}").is_dir()
            and (folder / "records" / f"{seq}__deep32.json").is_file()
        ]
        if len(matches) != 1:
            raise ValueError(f"Require one audited historical Deep32 record for {seq}")
        responses[seq] = (read(matches[0]), str(matches[0]), file_hash(matches[0]))
    return ids, responses


@torch.inference_mode()
def run(args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as backend

    if args.repeats < 3 or args.warmups < 1:
        raise ValueError("Require >=3 measured repeats and >=1 warmup")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    locks = []
    for gpu in (0, 1):
        lock = (TOME.parent / f"gpu_{gpu}.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    if not idle([0, 1]):
        raise RuntimeError("Both GPUs must be idle for historical placement")
    for root in (TOME, DEEP):
        if read(root / "report/validation.json")["state"] != "complete":
            raise ValueError("Historical full-test validation incomplete")
    source = read(PILOT / "source_contract.json")
    previous = read(PILOT / "paired_direct_v2/contract.json")
    historical_contract = read(TOME / "performance/contract.json")
    runtime = {
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "backend_source_sha256": file_hash(backend.__file__),
        "backend_fast_kernels": {
            name: getattr(backend, name) is not None
            for name in historical_contract["backend_fast_kernels"]
        },
    }
    if any(runtime[k] != historical_contract[k] for k in runtime):
        raise ValueError("Pinned model runtime differs from historical experiment")
    calibration_file = Path(
        "/data/shared/ntu_mesh_attention_sink_20261021/run_v3/deep_sink_calibration.json"
    )
    calibration_hash = file_hash(calibration_file)
    spec = read(REPO / "configs/eval/ntu_mesh_deep_sink_budgets_20261022.json")
    if calibration_hash != spec["calibration_sha256"]:
        raise ValueError("Frozen Deep4 calibration changed")
    adapter = ComparisonAdapter(read(calibration_file))
    contract = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "conditions": CONDITIONS,
        "model": previous["model"],
        "input": previous["input"],
        "prompt_sha256": previous["prompt_sha256"],
        "runtime": runtime,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "modes": ["fixed_64"],
        "calibration_sha256": calibration_hash,
        "hardware_before": gpu_snapshot(),
        "accuracy_scope": "reuse audited 3291-clip results; no new accuracy evaluation",
        "performance_scope": "fresh all four conditions; five original clips; 12 separate images; warm batch-one; 64 generated tokens / 63 cached calls; randomized condition order",
        "throughput": "reciprocal mean of per-clip median model latency, excludes CPU crop/processor/H2D",
        "memory": "mean over clips of summed independent per-GPU allocated peaks including weights; not simultaneous or reserved",
        "flops": "separate untimed arithmetic estimate using existing ToMe mapping, multiply-add=2; excludes norm/activation/softmax/transcendental/index/sort kernels",
    }
    atomic_json(output / "contract.json", contract)
    receipts = freeze_sources(output)
    atomic_json(output / "status.json", {"state": "loading"})
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_model(args.model, source["hf_model_manifest"])
    print("Pinned checkpoint and runtime verified", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    if not all(
        np.array_equal(v, [0.5] * 3)
        for v in (
            processor.image_processor.image_mean,
            processor.image_processor.image_std,
        )
    ):
        raise ValueError("Processor normalization differs")
    placement = {
        key: int(value) if str(value).isdigit() else value
        for key, value in previous["model"]["device_map"].items()
    }
    model, loading = load_checkpoint(
        Qwen3_5ForConditionalGeneration, args.model, placement
    )
    atomic_json(output / "loading.json", loading)
    sync()
    gc.collect()
    for gpu in (0, 1):
        with torch.cuda.device(gpu):
            torch.cuda.empty_cache()
    resident = [torch.cuda.memory_allocated(gpu) / 2**30 for gpu in (0, 1)]
    reference = {
        row["sequence_id"]: row
        for line in (PILOT / "paired_direct_v2/predictions.jsonl")
        .read_text()
        .splitlines()
        if (row := json.loads(line))["condition"] == "full"
    }
    old_ids, deep_references = prior_ids([c["sequence_id"] for c in source["clips"]])
    atomic_json(
        output / "deep32_reference_receipts.json",
        {
            seq: {"path": path, "sha256": digest}
            for seq, (_, path, digest) in deep_references.items()
        },
    )
    records, ids, parity = [], {}, {}
    for clip_index, clip in enumerate(source["clips"]):
        seq = clip["sequence_id"]
        images, hashes = images_for_clip(PILOT, clip)
        if hashes != reference[seq]["frame_hashes"]:
            raise ValueError("Original five-clip frame hashes changed")
        prompt = source["direct_contract"]["prompt"]
        print(f"Clip {clip_index + 1}/5: native/zero-merge parity", flush=True)
        parity[seq] = zero_parity(
            model, processor, images, prompt, reference[seq]["response"]
        )
        inputs = process_images(processor, model, images, prompt)
        plan = adapter.prepare(
            model.model.visual,
            inputs["pixel_values"],
            inputs["image_grid_thw"],
            "deep32",
        )
        old_deep = deep_references[seq][0]
        if (
            plan.counts() != old_deep["token_counts"]
            or adapter.anchors != old_deep["anchors"]
        ):
            raise ValueError("Deep32 selection differs from full-test inference")
        features = adapter.vision(
            model.model.visual, inputs["pixel_values"], inputs["image_grid_thw"], plan
        )
        prepared, next_position, _ = adapter.language(model, inputs, features, plan)
        from motion_understanding.inference.qwen_mesh_token_drop import (
            greedy_from_embeds,
        )

        eos_ids, _ = greedy_from_embeds(
            model, prepared, next_position, max_new_tokens=192
        )
        response = processor.tokenizer.decode(eos_ids, skip_special_tokens=True).strip()
        if response != old_deep["response"] or eos_ids != old_deep["generated_ids"]:
            raise ValueError("Deep32 full-test EOS response/IDs differ")
        parity[seq]["deep32_historical_selection_response_ids_exact"] = True
        atomic_json(output / "parity.json", parity)
        del inputs, plan, features, prepared
        rng = random.Random(clip_index)
        for kind, count in (
            ("warmup", args.warmups),
            ("measured", args.repeats),
            ("flops", 1),
        ):
            for repeat in range(count):
                order = list(CONDITIONS)
                rng.shuffle(order)
                for condition in order:
                    exclusive_gpus()
                    gc.collect()
                    row = request(
                        model,
                        processor,
                        images,
                        prompt,
                        condition,
                        mode="fixed_64",
                        budget=64,
                        profile=kind == "flops",
                        adapter=adapter,
                        flop_mapping=tome_flop_mapping,
                    )
                    key = seq, condition
                    if (
                        ids.setdefault(key, row["generated_ids"])
                        != row["generated_ids"]
                    ):
                        raise ValueError("Warm/timed/profiled IDs differ")
                    expected = (
                        parity[seq]["fixed64_ids"]
                        if condition == "full"
                        else old_ids.get(key)
                    )
                    if expected is not None and row["generated_ids"] != expected:
                        raise ValueError("Historical fixed64 IDs differ")
                    if condition == "deep32":
                        if (
                            adapter.anchors != old_deep["anchors"]
                            or row["token_counts"] != old_deep["token_counts"]
                        ):
                            raise ValueError("Timed Deep32 anchor/count audit failed")
                        row["anchors"] = adapter.anchors
                    if condition == "tome_r4":
                        validate_tome_counts(
                            row["token_counts"],
                            r=4,
                            depth=len(model.model.visual.blocks),
                        )
                    row.update(
                        sequence_id=seq, frame_hashes=hashes, kind=kind, repeat=repeat
                    )
                    with (output / "measurements.jsonl").open("a") as handle:
                        handle.write(json.dumps(row) + "\n")
                    records.append(row)
                    atomic_json(
                        output / "status.json",
                        {
                            "state": "running",
                            "records": len(records),
                            "completed_clips": clip_index,
                        },
                    )
                print(
                    f"Clip {clip_index + 1}/5: {kind} {repeat + 1}/{count}", flush=True
                )
        for image in images:
            image.close()
    audit_performance(
        records, list(reference), CONDITIONS, args.warmups, args.repeats, ("fixed_64",)
    )
    for path, digest in receipts.items():
        if file_hash(Path(path)) != digest:
            raise ValueError(f"Execution source changed: {path}")
    result = summarize(records, resident, conditions=CONDITIONS, modes=("fixed_64",))
    atomic_json(output / "summary.json", result)
    atomic_json(
        output / "validation.json",
        {
            "state": "complete",
            "unique_complete_coverage": True,
            "native_zero_merge_and_historical_output_parity": True,
            "deep32_full_test_anchors_counts_eos_ids_exact": True,
            "timed_profiled_ids_exact": True,
            "frozen_sources_unchanged": True,
            "measurements_sha256": file_hash(output / "measurements.jsonl"),
            "hardware_after": gpu_snapshot(),
        },
    )
    atomic_json(
        output / "status.json",
        {
            "state": "complete",
            "clips": 5,
            "warmups": 20 * args.warmups,
            "measured_requests": 20 * args.repeats,
            "flop_profiles": 20,
        },
    )
    print(
        "COMPLETE " + json.dumps(result["modes"]["fixed_64"]["conditions"]), flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, default=Path("/data/shared/models/Qwen3.5-9B")
    )
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        if args.output.exists():
            atomic_json(args.output / "failure.json", {"error": repr(error)})
        raise


if __name__ == "__main__":
    main()
