"""Fresh full/drop throughput sweep over controlled mesh input lengths."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys

import numpy as np
import torch

from benchmark_ntu_mesh_token_drop import gpu_snapshot, request, sync
from run_ntu_mesh_token_drop import check_model, images_for_clip
from motion_understanding.inference.qwen_mesh_length_benchmark import (
    CONDITIONS, frame_indices, summarize, workload_hash,
)
from motion_understanding.inference.qwen_mesh_token_drop import (
    build_selected_language_input, select_mesh_groups, selected_vision_features,
)
from motion_understanding.inference.qwen_mesh_token_drop_performance import decode_after_prefill
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


@torch.inference_mode()
def native_parity(model, processor, images, prompt):
    """Untimed native all-keep vision, logits, and fixed-64 generation checks."""
    message = [{"role": "user", "content": [{"type": "image"} for _ in images]
                + [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(
        message, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    device = model.get_input_embeddings().weight.device
    inputs = processor(
        text=[text], images=images, return_tensors="pt", min_pixels=4096,
        max_pixels=200704, return_mm_token_type_ids=True,
    ).to(device)
    vision = model.model.visual
    vision_device = next(vision.parameters()).device
    pixels, grid = inputs["pixel_values"].to(vision_device), inputs["image_grid_thw"].to(vision_device)
    selection = select_mesh_groups(pixels, grid, drop=False)
    features = selected_vision_features(vision, pixels, grid, selection)
    native = torch.cat(model.get_image_features(
        inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True,
    ).pooler_output)
    torch.testing.assert_close(features.to(native), native, rtol=0, atol=0)
    prepared, next_position, keep = build_selected_language_input(model, inputs, features, selection)
    a = model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].clone()
    b = model(**prepared, logits_to_keep=1, use_cache=False).logits[:, -1].clone()
    torch.testing.assert_close(a, b, atol=0.02, rtol=0.01)
    if a.argmax(-1).item() != b.argmax(-1).item():
        raise ValueError("Native prefill argmax mismatch")
    output = model(**prepared, use_cache=True, logits_to_keep=1, return_dict=True)
    ids = decode_after_prefill(model, output, int(keep.sum()), next_position, budget=64, stop_at_eos=False)
    del output
    generation = deepcopy(model.generation_config)
    # None falls back to the model's EOS in HF; an empty list disables stopping.
    generation.eos_token_id = []
    generation.pad_token_id = processor.tokenizer.pad_token_id
    generation.do_sample = False
    generation.max_new_tokens = 64
    generation.use_cache = True
    native_ids = model.generate(
        **inputs, generation_config=generation, logits_to_keep=1,
    )[0, inputs["input_ids"].shape[1]:].tolist()
    if native_ids != ids:
        raise ValueError(f"Native fixed-64 generation differs: native={native_ids}, selected={ids}")
    return {
        "number_of_frames": len(images), "native_vision_exact": True,
        "prefill_logits_max_abs_error": (a - b).abs().max().item(),
        "prefill_argmax_exact": True, "native_fixed_64_generation_exact": True,
        "generated_ids": ids,
    }


@torch.inference_mode()
def run(args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as backend

    if args.warmups < 1 or args.repeats < 3:
        raise ValueError("At least one warmup and three measured repeats required")
    if len(set(args.frames)) != len(args.frames) or any(n < 1 for n in args.frames):
        raise ValueError("Use distinct positive frame counts")
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True,
    ).strip()
    if active:
        raise RuntimeError(f"Preserve existing GPU jobs; active PIDs: {active}")
    source = json.loads((args.source_root / "source_contract.json").read_text())
    previous = json.loads((args.source_root / "paired_direct_v2/contract.json").read_text())
    if len(source["clips"]) != 5:
        raise ValueError("Expected the historical five workloads")
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "status.json", {"state": "loading"})
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_model(args.model_path, source["hf_model_manifest"])
    print("Pinned checkpoint checksums passed", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    if not (np.array_equal(processor.image_processor.image_mean, [0.5] * 3)
            and np.array_equal(processor.image_processor.image_std, [0.5] * 3)):
        raise ValueError("Foreground selection requires native 0.5 mean/std")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={k: int(v) if v.isdigit() else v for k, v in previous["model"]["device_map"].items()},
    ).eval().requires_grad_(False)
    sync()
    gc.collect()
    for gpu in (0, 1):
        with torch.cuda.device(gpu):
            torch.cuda.empty_cache()
    resident = [torch.cuda.memory_allocated(gpu) / 2**30 for gpu in (0, 1)]
    images, workloads = {}, {}
    for clip in source["clips"]:
        clip_id = clip["sequence_id"]
        originals, hashes = images_for_clip(args.source_root, clip)
        images[clip_id] = originals
        source_files = list(hashes)
        workloads[clip_id] = {}
        for n in args.frames:
            indices = frame_indices(n, len(originals))
            workload = {
                "sequence_id": clip_id, "number_of_frames": n,
                "construction": "even endpoint subsample" if n < 12 else "original twelve" if n == 12 else "adjacent frame repetition; controlled length only",
                "source_sample_indices": indices,
                "original_source_frame_indices": [clip["frames"][i]["source_frame_index"] for i in indices],
                "ordered_frame_files": [source_files[i] for i in indices],
                "ordered_frame_sha256": [hashes[source_files[i]] for i in indices],
                "ordered_image_sizes": [originals[i].size for i in indices],
            }
            workloads[clip_id][str(n)] = workload
    code_files = [Path(__file__), Path("scripts/benchmark_ntu_mesh_token_drop.py"), Path("scripts/run_ntu_mesh_token_drop.py")]
    for name in ("qwen_mesh_length_benchmark", "qwen_mesh_token_drop", "qwen_mesh_token_drop_performance"):
        module = __import__(f"motion_understanding.inference.{name}", fromlist=["__file__"])
        code_files.append(Path(module.__file__))
    snapshot = args.output / "source_snapshot"
    snapshot.mkdir()
    for file in code_files:
        shutil.copy2(file, snapshot / file.name)
    contract = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "source_contract_sha256": file_hash(args.source_root / "source_contract.json"),
        "quality_contract_sha256": file_hash(args.source_root / "paired_direct_v2/contract.json"),
        "model": previous["model"], "drop": previous["drop"],
        "prompt": source["direct_contract"]["prompt"], "prompt_sha256": previous["prompt_sha256"],
        "frame_counts": args.frames, "sequence_ids": list(images), "workloads": workloads,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "hardware_before": gpu_snapshot(), "resident_allocated_gib_per_gpu": resident,
        "backend": {name: str(getattr(backend, name)) for name in (
            "causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule",
        )},
        "code_sha256": {str(p.resolve()): file_hash(p) for p in code_files},
        "protocol": {
            "batch_size": 1, "warmups": args.warmups, "repeats": args.repeats,
            "output_tokens": 64, "cached_steps": 63, "ignore_eos": True,
            "input_type": "chronological separate images; native image duplication, not native video pairing",
            "min_pixels": 4096, "max_pixels_per_image": 200704,
            "pair_order": "seed 0, alternate within case, balanced over consecutive pairs",
            "case_order": "seed 0 shuffled frame counts for each clip",
            "model_time": "selection + vision + packing + LM prefill + cached decode",
            "input_time": "HF chat template + processor + H2D from decoded PIL images",
            "excluded": "disk/PNG decode, mesh extraction/render, model loading, parity, preflight; no FLOP profile",
            "aggregation": "median of repeats per clip, mean of five clip medians; frames/s=N/mean latency, videos/s=1/mean latency",
            "memory": "independent per-GPU PyTorch allocated peaks including weights; summed peaks are not simultaneous memory",
            "clocks": "default GPU clocks and power limits",
            "scope": "controlled input-length performance; repeated frames are not longer natural videos; no accuracy claim",
        },
    }
    atomic_json(args.output / "contract.json", contract)
    prompt = contract["prompt"]
    clip_id = contract["sequence_ids"][0]
    parity = []
    for n in sorted({min(args.frames), 12, max(args.frames)} & set(args.frames)):
        print(f"Native all-keep parity at {n} frames", flush=True)
        expanded = [images[clip_id][i] for i in frame_indices(n)]
        parity.append(native_parity(model, processor, expanded, prompt))
        atomic_json(args.output / "parity.json", parity)
        gc.collect()
    # Exercise both conditions at the longest length before committing to the sweep.
    preflight = []
    for condition in CONDITIONS:
        print(f"Longest-input preflight: {max(args.frames)} frames {condition}", flush=True)
        expanded = [images[clip_id][i] for i in frame_indices(max(args.frames))]
        gc.collect()
        preflight.append(request(model, processor, expanded, prompt, condition, mode="fixed_64", budget=64))
    atomic_json(args.output / "preflight.json", preflight)
    records, completed = [], 0
    rng = random.Random(0)
    for clip_id in contract["sequence_ids"]:
        lengths = list(args.frames)
        rng.shuffle(lengths)
        for n in lengths:
            expanded = [images[clip_id][i] for i in frame_indices(n)]
            first_order = list(CONDITIONS)
            rng.shuffle(first_order)
            print(f"Case {completed+1}/{len(images)*len(args.frames)} {clip_id}, {n} frames", flush=True)
            for iteration in range(args.warmups + args.repeats):
                order = first_order if iteration % 2 == 0 else first_order[::-1]
                for condition in order:
                    gc.collect()
                    record = request(model, processor, expanded, prompt, condition, mode="fixed_64", budget=64)
                    record.update(
                        number_of_frames=n, sequence_id=clip_id,
                        workload_sha256=workload_hash(workloads[clip_id][str(n)]),
                        repeat=iteration-args.warmups, order=order.index(condition),
                        kind="warmup" if iteration < args.warmups else "measured",
                    )
                    records.append(record)
                    with (args.output / "measurements.jsonl").open("a") as handle:
                        handle.write(json.dumps(record) + "\n")
                        handle.flush()
            completed += 1
            atomic_json(args.output / "status.json", {
                "state": "running", "completed_cases": completed,
                "total_cases": len(images)*len(args.frames), "requests_saved": len(records),
            })
            for condition in CONDITIONS:
                case = [r["times_seconds"]["model_total"] for r in records
                        if (r["sequence_id"],r["number_of_frames"],r["condition"],r["kind"])
                        == (clip_id,n,condition,"measured")]
                print(f"  {condition}: median {np.median(case):.3f}s; {n/np.median(case):.2f} frames/s", flush=True)
    summary = summarize(records, contract)
    summary["hardware_after"] = gpu_snapshot()
    summary["parity_frame_counts"] = [p["number_of_frames"] for p in parity]
    atomic_json(args.output / "summary.json", summary)
    atomic_json(args.output / "status.json", {
        "state": "complete", "completed_cases": completed,
        "measured_requests": summary["measured_requests"], "warmup_requests": summary["warmup_requests"],
    })
    print("COMPLETE " + json.dumps([
        {"frames": p["number_of_frames"], "speedup": p["model_speedup"]} for p in summary["points"]
    ]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[4, 8, 12, 24, 48, 96])
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        if (args.output / "status.json").exists():
            atomic_json(args.output / "status.json", {"state": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
