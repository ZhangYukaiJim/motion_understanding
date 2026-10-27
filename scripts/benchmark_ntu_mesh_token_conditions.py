"""Four-condition warm batch-one performance on the same five NTU Direct inputs."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import shlex
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from motion_understanding.inference.qwen_mesh_token_conditions import (
    CONDITIONS,
    PROTOCOL,
    crop_mesh_images,
    prepare_condition,
    condition_vision_features,
    condition_language_input,
)
from motion_understanding.inference.qwen_mesh_token_drop_performance import (
    arithmetic_flop_mapping,
    decode_after_prefill,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from run_ntu_mesh_token_drop import check_model, images_for_clip


PHASES = ("select", "vision", "pack", "prefill", "decode")


def sync(gpus=(0, 1)):
    for gpu in gpus:
        torch.cuda.synchronize(gpu)


def gpu_snapshot(gpus=(0, 1)):
    return subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={','.join(map(str, gpus))}",
            "--query-gpu=index,name,uuid,driver_version,memory.total,"
            "memory.used,temperature.gpu,clocks.current.sm,clocks.current.memory,power.limit",
            "--format=csv",
        ],
        text=True,
    )


@torch.inference_mode()
def request(
    model,
    processor,
    images,
    prompt,
    condition,
    *,
    mode,
    budget,
    profile=False,
    adapter=None,
    flop_mapping=None,
    gpus=(0, 1),
):
    """Measure from decoded images; count FLOPs in separate, untimed passes."""
    device = model.get_input_embeddings().weight.device
    vision = model.model.visual
    vision_device = next(vision.parameters()).device
    for gpu in gpus:
        torch.cuda.reset_peak_memory_stats(gpu)
    sync(gpus)
    total_start = time.perf_counter()
    crop_metadata = None
    processed_images = images
    if condition == "cropped_input":
        processed_images, crop_metadata = crop_mesh_images(images)
    message = [
        {
            "role": "user",
            "content": [{"type": "image"} for _ in images]
            + [{"type": "text", "text": prompt}],
        }
    ]
    text = processor.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = processor(
        text=[text],
        images=processed_images,
        return_tensors="pt",
        min_pixels=4096,
        max_pixels=200704,
        return_mm_token_type_ids=True,
    )
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
        if isinstance(value, torch.Tensor)
    }
    pixels = inputs["pixel_values"].to(vision_device)
    grid = inputs["image_grid_thw"].to(vision_device)
    sync(gpus)
    model_start = time.perf_counter()
    times, flops, operators = {}, {}, {}

    def phase(name, fn):
        counter = (
            FlopCounterMode(
                display=False,
                custom_mapping=(flop_mapping or arithmetic_flop_mapping)(),
            )
            if profile
            else None
        )
        start = time.perf_counter()
        with counter if profile else nullcontext():
            result = fn()
        sync(gpus)
        times[name] = time.perf_counter() - start
        if profile:
            flops[name] = counter.get_total_flops()
            operators[name] = {
                str(op): int(value)
                for op, value in counter.get_flop_counts()["Global"].items()
            }
        return result

    selection = phase(
        "select",
        lambda: (adapter.prepare if adapter else prepare_condition)(
            vision, pixels, grid, condition
        ),
    )
    features = phase(
        "vision",
        lambda: (adapter.vision if adapter else condition_vision_features)(
            vision, pixels, grid, selection
        ),
    )
    prepared, next_position, keep = phase(
        "pack",
        lambda: (adapter.language if adapter else condition_language_input)(
            model, inputs, features, selection
        ),
    )
    output = phase(
        "prefill",
        lambda: model(
            **prepared,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        ),
    )
    ttft = time.perf_counter() - model_start
    ids = phase(
        "decode",
        lambda: decode_after_prefill(
            model,
            output,
            int(keep.sum()),
            next_position,
            budget=budget,
            stop_at_eos=mode == "direct_eos",
        ),
    )
    end = time.perf_counter()
    record = {
        "condition": condition,
        "gpu_indices": list(gpus),
        "crop_metadata": crop_metadata,
        "image_grid_thw": grid.tolist(),
        "mode": mode,
        "profiled": profile,
        "times_seconds": {
            "preprocess_h2d": model_start - total_start,
            **times,
            "model_total": end - model_start,
            "decoded_images_to_output": end - total_start,
            "model_prefill_completion": ttft,
        },
        "token_counts": selection.counts(),
        "language_prefix_length": int(keep.sum()),
        "generated_tokens": len(ids),
        "generated_ids": ids,
        "cached_decode_steps": len(ids) - 1,
        "decode_tokens_per_second": (len(ids) - 1) / times["decode"],
        "peak_allocated_gib_per_gpu": [
            torch.cuda.max_memory_allocated(gpu) / 2**30 for gpu in gpus
        ],
        "peak_reserved_gib_per_gpu": [
            torch.cuda.max_memory_reserved(gpu) / 2**30 for gpu in gpus
        ],
    }
    if profile:
        record.update(
            flops_by_phase=flops,
            flops_total=sum(flops.values()),
            flops_by_operator=operators,
        )
    if condition == "cropped_input":
        for image in processed_images:
            image.close()
    return record


def summarize(
    records, resident, *, conditions=CONDITIONS, modes=("fixed_64", "direct_eos")
):
    measured = [r for r in records if r["kind"] == "measured"]
    profiles = [r for r in records if r["kind"] == "flops"]
    summary = {"complete": True, "model_resident_gib_per_gpu": resident, "modes": {}}
    for mode in modes:
        result = {"conditions": {}, "clips": []}
        for condition in conditions:
            clip_summaries = []
            for clip in dict.fromkeys(r["sequence_id"] for r in measured):
                trials = [
                    r
                    for r in measured
                    if r["sequence_id"] == clip
                    and r["condition"] == condition
                    and r["mode"] == mode
                ]
                medians = {
                    key: statistics.median(r["times_seconds"][key] for r in trials)
                    for key in trials[0]["times_seconds"]
                }
                peak = [
                    statistics.median(
                        r["peak_allocated_gib_per_gpu"][gpu] for r in trials
                    )
                    for gpu in range(len(resident))
                ]
                item = {
                    "sequence_id": clip,
                    "condition": condition,
                    "repeats": len(trials),
                    "median_seconds": medians,
                    "iqr_model_seconds": np.percentile(
                        [r["times_seconds"]["model_total"] for r in trials], [25, 75]
                    ).tolist(),
                    "peak_allocated_gib_per_gpu": peak,
                    "sum_per_gpu_peak_allocated_gib": sum(peak),
                    "additional_above_resident_gib": sum(peak) - sum(resident),
                    "decode_tokens_per_second": statistics.median(
                        r["decode_tokens_per_second"] for r in trials
                    ),
                    "generated_tokens": trials[0]["generated_tokens"],
                    "prefix_tokens": trials[0]["language_prefix_length"],
                    "visual_tokens": trials[0]["token_counts"][
                        "language_visual_tokens_kept"
                    ],
                }
                profile = next(
                    r
                    for r in profiles
                    if r["sequence_id"] == clip
                    and r["condition"] == condition
                    and r["mode"] == mode
                )
                item.update(
                    flops_by_phase=profile["flops_by_phase"],
                    flops_total=profile["flops_total"],
                )
                result["clips"].append(item)
                clip_summaries.append(item)
            mean_time = {
                key: statistics.mean(r["median_seconds"][key] for r in clip_summaries)
                for key in clip_summaries[0]["median_seconds"]
            }
            result["conditions"][condition] = {
                "mean_clip_median_seconds": mean_time,
                "model_videos_per_second": 1 / mean_time["model_total"],
                "decoded_images_to_output_videos_per_second": 1
                / mean_time["decoded_images_to_output"],
                "cached_decode_tokens_per_second": sum(
                    r["generated_tokens"] - 1 for r in clip_summaries
                )
                / sum(r["median_seconds"]["decode"] for r in clip_summaries),
                "mean_sum_per_gpu_peak_allocated_gib": statistics.mean(
                    r["sum_per_gpu_peak_allocated_gib"] for r in clip_summaries
                ),
                "max_sum_per_gpu_peak_allocated_gib": max(
                    r["sum_per_gpu_peak_allocated_gib"] for r in clip_summaries
                ),
                "mean_additional_above_resident_gib": statistics.mean(
                    r["additional_above_resident_gib"] for r in clip_summaries
                ),
                "mean_flops": statistics.mean(r["flops_total"] for r in clip_summaries),
                "mean_flops_by_phase": {
                    key: statistics.mean(
                        r["flops_by_phase"][key] for r in clip_summaries
                    )
                    for key in PHASES
                },
            }
        result["comparison"] = {}
        full = result["conditions"].get("full")
        for condition in conditions if full is not None else ():
            if condition == "full":
                continue
            other = result["conditions"][condition]
            result["comparison"][condition] = {
                "flops_removed_fraction": 1 - other["mean_flops"] / full["mean_flops"],
                "model_throughput_ratio": other["model_videos_per_second"]
                / full["model_videos_per_second"],
                "peak_allocated_removed_fraction": 1
                - other["mean_sum_per_gpu_peak_allocated_gib"]
                / full["mean_sum_per_gpu_peak_allocated_gib"],
            }
        summary["modes"][mode] = result
    return summary


@torch.inference_mode()
def run(args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as backend

    if args.repeats < 3 or args.warmups < 1:
        raise ValueError("Use at least three repeats and one warmup per case")
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if active:
        raise RuntimeError(f"Preserve existing GPU jobs; active compute PIDs: {active}")
    source = json.loads((args.root / "source_contract.json").read_text())
    previous = json.loads(
        (args.root / "paired_direct_v2" / "contract.json").read_text()
    )
    reference = [
        json.loads(line)
        for line in (args.root / "paired_direct_v2" / "predictions.jsonl")
        .read_text()
        .splitlines()
    ]
    output = args.root / args.run_name
    output.mkdir(exist_ok=False)
    atomic_json(output / "status.json", {"state": "loading", "completed_clips": 0})
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_model(args.model_path, source["hf_model_manifest"])
    print("Pinned checkpoint checksums passed", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    if not (
        np.array_equal(processor.image_processor.image_mean, [0.5] * 3)
        and np.array_equal(processor.image_processor.image_std, [0.5] * 3)
    ):
        raise ValueError("Mesh selection requires native 0.5 mean/std")
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model_path,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={
                key: int(value) if value.isdigit() else value
                for key, value in previous["model"]["device_map"].items()
            },
        )
        .eval()
        .requires_grad_(False)
    )
    sync()
    gc.collect()
    for gpu in (0, 1):
        with torch.cuda.device(gpu):
            torch.cuda.empty_cache()
    resident = [torch.cuda.memory_allocated(gpu) / 2**30 for gpu in (0, 1)]
    code_files = [
        Path(__file__),
        Path("scripts/run_ntu_mesh_token_drop.py"),
        Path("src/motion_understanding/inference/qwen_mesh_token_conditions.py"),
        Path("src/motion_understanding/inference/ntu_mesh_token_drop_evaluation.py"),
    ]
    for module_name in ("qwen_mesh_token_drop", "qwen_mesh_token_drop_performance"):
        module = __import__(
            f"motion_understanding.inference.{module_name}", fromlist=["__file__"]
        )
        code_files.append(Path(module.__file__))
    contract = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "source_contract_sha256": file_hash(args.root / "source_contract.json"),
        "quality_contract_sha256": file_hash(
            args.root / "paired_direct_v2" / "contract.json"
        ),
        "model": previous["model"],
        "input": previous["input"],
        "prompt": previous["prompt"],
        "prompt_sha256": previous["prompt_sha256"],
        "drop": previous["drop"],
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "hardware_before": gpu_snapshot(),
        "resident_allocated_gib_per_gpu": resident,
        "backend": {
            name: str(getattr(backend, name))
            for name in (
                "causal_conv1d_fn",
                "causal_conv1d_update",
                "chunk_gated_delta_rule",
                "fused_recurrent_gated_delta_rule",
            )
        },
        "protocol": {
            "batch_size": 1,
            "warmups_per_clip_condition_mode": args.warmups,
            "measured_repeats_per_clip_condition_mode": args.repeats,
            "pair_order_seed": 0,
            "fixed_64": "64 greedy outputs ignoring EOS, 1 prefill + 63 cached steps; timing control only",
            "direct_eos": "unchanged Direct, greedy, stop on EOS, maximum 192 tokens",
            "model_time": "selection + native patch embedding/vision + packing + LM prefill + cached decode",
            "input_time": "chat template + HF preprocessing + H2D from decoded PIL images",
            "excluded": "disk read/PNG decode, mesh extraction/rendering, model loading, parity checks, FLOP profiling",
            "synchronization": "both GPUs before input, after H2D and each model phase",
            "aggregation": "per-clip medians, then mean across five clips; videos/s = 5/sum(medians)",
            "memory": "PyTorch allocated, sum of independent per-GPU peaks (upper bound on simultaneous total); resident weights included",
            "reserved": "raw records only; shared warm allocator pool depends on prior requests",
            "flops": "separate TorchDispatch passes; multiply-add=2; dense-equivalent SDPA QK+AV incl causal triangle; basic floating arithmetic/reductions included for DeltaNet; transcendental/norm/activation/softmax kernels and integer/index/memory work omitted",
            "clocks": "default GPU clocks and power limits; no system settings changed",
        },
        "code_sha256": {str(path.resolve()): file_hash(path) for path in code_files},
    }
    contract["new_condition_protocol"] = PROTOCOL
    atomic_json(output / "contract.json", contract)
    snapshot = output / "code_snapshots"
    snapshot.mkdir()
    for path in code_files:
        if file_hash(path) != contract["code_sha256"][str(path.resolve())]:
            raise ValueError("Execution source changed before snapshot")
        (snapshot / path.name).write_bytes(path.read_bytes())
    records = []
    rng = random.Random(0)

    def save(record):
        records.append(record)
        with (output / "measurements.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
            handle.flush()

    direct_reference = {}
    for clip_index, clip in enumerate(source["clips"]):
        images, hashes = images_for_clip(args.root, clip)
        for condition in CONDITIONS[:2]:
            ref = next(
                r
                for r in reference
                if r["sequence_id"] == clip["sequence_id"]
                and r["condition"] == condition
            )
            if ref["frame_hashes"] != hashes:
                raise ValueError(
                    "Benchmark input differs from the classification input"
                )
        print(
            f"Clip {clip_index + 1}/5 {clip['sequence_id']}: warmup and matched timings",
            flush=True,
        )
        for mode, budget in (("fixed_64", 64), ("direct_eos", 192)):
            for repeat in range(args.warmups + args.repeats):
                order = list(CONDITIONS)
                rng.shuffle(order)
                for condition in order:
                    gc.collect()
                    record = request(
                        model,
                        processor,
                        images,
                        source["direct_contract"]["prompt"],
                        condition,
                        mode=mode,
                        budget=budget,
                    )
                    record.update(
                        sequence_id=clip["sequence_id"],
                        action=clip["action"],
                        repeat=repeat - args.warmups,
                        order=order.index(condition),
                        kind="warmup" if repeat < args.warmups else "measured",
                    )
                    if mode == "direct_eos":
                        response = processor.tokenizer.decode(
                            record["generated_ids"], skip_special_tokens=True
                        ).strip()
                        key = (clip["sequence_id"], condition)
                        if condition in CONDITIONS[:2]:
                            expected = next(
                                r["response"]
                                for r in reference
                                if r["sequence_id"] == key[0]
                                and r["condition"] == key[1]
                            )
                        else:
                            expected = direct_reference.setdefault(key, response)
                        if response != expected:
                            raise ValueError("Repeated Direct response changed")
                        record["classification_response_exact"] = True
                        record["response"] = response
                    elif (
                        record["generated_tokens"] != 64
                        or record["cached_decode_steps"] != 63
                    ):
                        raise ValueError("Fixed-output work is not matched")
                    save(record)
        print(f"Clip {clip_index + 1}/5: separate FLOP passes", flush=True)
        for mode, budget in (("fixed_64", 64), ("direct_eos", 192)):
            for condition in CONDITIONS:
                gc.collect()
                record = request(
                    model,
                    processor,
                    images,
                    source["direct_contract"]["prompt"],
                    condition,
                    mode=mode,
                    budget=budget,
                    profile=True,
                )
                # Profile decomposition can alter arithmetic; require the same generated sequence.
                timed = next(
                    r
                    for r in records
                    if r["kind"] == "measured"
                    and r["sequence_id"] == clip["sequence_id"]
                    and r["condition"] == condition
                    and r["mode"] == mode
                )
                if record["generated_ids"] != timed["generated_ids"]:
                    raise ValueError(
                        "FLOP profile generation differs from the timed path"
                    )
                record.update(
                    sequence_id=clip["sequence_id"], action=clip["action"], kind="flops"
                )
                save(record)
        for image in images:
            image.close()
        atomic_json(
            output / "status.json",
            {"state": "running", "completed_clips": clip_index + 1},
        )
        print(f"Clip {clip_index + 1}/5 completed", flush=True)
    summary = summarize(records, resident)
    summary["hardware_after"] = gpu_snapshot()
    atomic_json(output / "summary.json", summary)
    atomic_json(
        output / "status.json",
        {
            "state": "complete",
            "completed_clips": 5,
            "measured_requests": 40 * args.repeats,
            "flop_profiles": 40,
        },
    )
    print(
        "COMPLETE "
        + json.dumps({m: x["comparison"] for m, x in summary["modes"].items()}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--run-name", default="four_condition_performance_v1")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
