"""Frozen-contract Qwen3.5-9B progressive ToMe performance/NTU accuracy stages."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import gc
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    validate_manifest,
)
from motion_understanding.inference.ntu_mesh_tome_evaluation import (
    accuracy_conditions,
    audit_performance,
    performance_conditions,
    validate_coverage,
    validate_tome_counts,
)
from motion_understanding.inference.qwen_mesh_token_drop import greedy_from_embeds
from motion_understanding.inference.qwen_mesh_token_drop_performance import (
    decode_after_prefill,
)
from motion_understanding.inference.qwen_mesh_token_conditions import (
    crop_mesh_images,
    PROTOCOL as BASELINE_PROTOCOL,
)
from motion_understanding.inference.qwen_mesh_tome import (
    PROTOCOL,
    ToMeAdapter,
    _attention,
    prepare_tome,
    tome_flop_mapping,
    tome_language_input,
    tome_vision_features,
)
from motion_understanding.utils.mesh_experiment import (
    atomic_json,
    file_hash,
    immutable_json,
)
from benchmark_ntu_mesh_token_conditions import gpu_snapshot, request, summarize, sync
from evaluate_ntu_mesh_token_conditions import native_parity, process_images
from evaluate_ntu_mesh_token_drop_full import original_test_images
from run_ntu_mesh_token_drop import check_model, images_for_clip, parse_response
from queue_ntu_mesh_tome import verify_preflight_inputs, verify_snapshot
from tome_performance_reference import combine_performance, validate_reference


def now():
    return datetime.now(timezone.utc).isoformat()


def json_file(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def load_checkpoint(model_class, model_path, device_map):
    # Transformers 5.8 may create a full FP32 temporary while finalizing loaded
    # Linear weights. Keep that transient allocation off the 24 GiB GPU.
    staged = len(device_map) == 1 and "" in device_map
    model, loading = model_class.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cpu"} if staged else device_map,
        output_loading_info=True,
    )
    if any(
        loading.get(key)
        for key in (
            "missing_keys",
            "mismatched_keys",
            "error_msgs",
            "conversion_errors",
        )
    ) or any(not key.startswith("mtp.") for key in loading["unexpected_keys"]):
        raise ValueError(f"Checkpoint did not load completely: {loading}")
    model.eval().requires_grad_(False)
    if staged:
        model.to(torch.device("cuda", device_map[""]))
        # Preserve placement metadata after the explicit CPU -> GPU transfer.
        model.hf_device_map = device_map
    # Transformers 5.8's loading-info dictionary contains sets, including an
    # empty missing_keys set; normalize these before writing an audit receipt.
    return model, json.loads(json.dumps(loading, default=sorted))


def idle(gpus):
    uuids = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
        text=True,
    )
    selected = {
        line.split(",")[1].strip()
        for line in uuids.splitlines()
        if int(line.split(",")[0]) in gpus
    }
    if len(selected) != len(gpus):
        raise ValueError("GPU inventory differs")
    active = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return not any(
        line.split(",")[0].strip() in selected for line in active.splitlines()
    )


@torch.inference_mode()
def zero_parity(model, processor, images, prompt, expected):
    result = native_parity(model, processor, images, prompt, expected)
    inputs = process_images(processor, model, images, prompt)
    vision = model.model.visual
    pixels = inputs["pixel_values"].to(next(vision.parameters()).device)
    grid = inputs["image_grid_thw"].to(pixels.device)
    plan = prepare_tome(vision, pixels, grid, 0)
    features = tome_vision_features(vision, pixels, grid, plan)
    native = torch.cat(
        model.get_image_features(pixels, grid, return_dict=True).pooler_output
    )
    torch.testing.assert_close(features, native, rtol=0, atol=0)
    prepared, next_position, keep = tome_language_input(model, inputs, features, plan)
    a = model(**inputs, use_cache=True, logits_to_keep=1)
    b = model(**prepared, use_cache=True, logits_to_keep=1)
    torch.testing.assert_close(a.logits, b.logits, rtol=0, atol=0)
    native_ids = decode_after_prefill(
        model,
        a,
        inputs["input_ids"].shape[1],
        next_position,
        budget=64,
        stop_at_eos=False,
    )
    selected_ids = decode_after_prefill(
        model, b, int(keep.sum()), next_position, budget=64, stop_at_eos=False
    )
    if native_ids != selected_ids:
        raise ValueError("Zero-merge fixed64 native generation differs")
    # Probe the actual custom QKV/RoPE/SDPA path, separately from the r=0 shortcut.
    hidden = vision.blocks[0].norm1(
        vision.patch_embed(pixels) + vision.fast_pos_embed_interpolate(grid)
    )
    angles = vision.rot_pos_emb(grid)
    raw_angles = torch.cat((angles, angles), -1)
    boundaries = torch.tensor(
        [0, *np.cumsum(plan.dense.raw_lengths).tolist()],
        device=pixels.device,
        dtype=torch.int32,
    )
    expected_attention = vision.blocks[0].attn(
        hidden,
        cu_seqlens=boundaries,
        position_embeddings=(raw_angles.cos(), raw_angles.sin()),
    )
    actual_attention, metric = _attention(
        vision.blocks[0].attn,
        hidden,
        angles,
        plan.dense.raw_lengths,
        plan.frames,
        False,
    )
    torch.testing.assert_close(actual_attention, expected_attention, rtol=0, atol=0)
    keys = (
        vision.blocks[0]
        .attn.qkv(hidden)
        .reshape(len(hidden), 3, vision.blocks[0].attn.num_heads, -1)[:, 1]
    )
    torch.testing.assert_close(
        metric,
        keys.float().mean(1).reshape(-1, 4, keys.shape[-1]).mean(1),
        rtol=0,
        atol=0,
    )
    validate_tome_counts(plan.counts(), r=0, depth=len(vision.blocks))
    return {
        **result,
        "tome_zero_vision_exact": True,
        "tome_zero_logits_exact": True,
        "tome_zero_fixed64_exact": True,
        "custom_attention_native_exact": True,
        "pre_rope_key_metric_exact": True,
        "fixed64_ids": native_ids,
    }


def load_context(config, args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as backend

    output_root = Path(config["output_root"])
    verify_snapshot(output_root)
    verify_preflight_inputs(output_root)

    full_root, pilot_root = Path(config["source_root"]), Path(config["pilot_root"])
    source = json_file(full_root / "source_contract.json")
    if file_hash(Path(source["source_manifest"])) != source["source_manifest_sha256"]:
        raise ValueError("Original NTU manifest changed")
    clips = validate_manifest(json_file(source["source_manifest"]))
    inventory_file = full_root / "source_reference/frame_inventory.json"
    if file_hash(inventory_file) != source["inventory_sha256"]:
        raise ValueError("Original frame inventory changed")
    pilot = json_file(pilot_root / "source_contract.json")
    previous = json_file(pilot_root / "paired_direct_v2/contract.json")
    if previous["prompt"] != source["direct_contract"]["prompt"]:
        raise ValueError("Direct prompt differs")
    requested = performance_conditions(config)
    folder = (
        "performance"
        if args.stage == "performance"
        else f"accuracy_worker_{args.worker_index}"
    )
    output = Path(config["output_root"]) / folder
    output.mkdir(exist_ok=True)
    lock = (output / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    single = config.get("placement", "two_gpu") == "single_gpu"
    gpus = [args.gpu] if single or args.stage == "accuracy" else [0, 1]
    if not idle(gpus):
        raise RuntimeError("Selected GPUs are occupied; preserve other jobs")
    contract = {
        "config_sha256": file_hash(args.config),
        "snapshot_manifest_sha256": file_hash(
            Path(config["output_root"]) / "snapshot_manifest.json"
        ),
        "model": {
            **previous["model"],
            "device_map": previous["model"]["device_map"]
            if args.stage == "performance" and not single
            else {"": args.gpu},
        },
        "input": previous["input"],
        "generation": previous["generation"],
        "prompt": previous["prompt"],
        "prompt_sha256": previous["prompt_sha256"],
        "protocol": PROTOCOL,
        "source_manifest_sha256": source["source_manifest_sha256"],
        "inventory_sha256": source["inventory_sha256"],
        "conditions": requested
        if args.stage == "performance"
        else accuracy_conditions(config),
        "baseline_protocol": BASELINE_PROTOCOL,
        "fresh_baseline_accuracy": config.get("fresh_baseline_accuracy", False),
        "gpu_indices": gpus,
        "worker": {"index": args.worker_index, "count": args.workers},
        "baseline_predictions_sha256": file_hash(
            full_root / "four_conditions_v1/predictions.jsonl"
        ),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "backend_source_sha256": file_hash(backend.__file__),
        "backend_fast_kernels": {
            name: getattr(backend, name) is not None
            for name in (
                "causal_conv1d_fn",
                "causal_conv1d_update",
                "chunk_gated_delta_rule",
                "fused_recurrent_gated_delta_rule",
            )
        },
        "stage": args.stage,
        "historical_performance_reference_sha256": file_hash(
            output_root / "historical_performance_reference.json"
        )
        if config.get("historical_performance_root")
        else None,
        "checkpoint_loading": "CPU BF16 staging then selected GPU transfer"
        if single or args.stage == "accuracy"
        else "native device-map loading",
        "performance": {
            "warmups": config["warmups"],
            "repeats": config["repeats"],
            "modes": ["fixed_64", "direct_eos"],
            "order_seed": 0,
            "timing": "warm batch-one; model vs decoded PIL/crop/processor/H2D inclusive; image disk/decode excluded",
            "flops": "separate untimed arithmetic estimate; multiply-add=2, dense QK/AV, basic floats and scatter additions; norm/transcendental/activation/softmax/index/sort kernels excluded",
            "memory": "single selected GPU allocated peak including weights; reserved separate"
            if single
            else "summed independent per-GPU allocated peaks including weights; not simultaneous totals or reserved",
        },
    }
    immutable_json(output / "contract.json", json.loads(json.dumps(contract)))
    if args.stage == "performance" and config.get("historical_performance_root"):
        atomic_json(
            output / "historical_comparability.json",
            validate_reference(config, contract, gpu_snapshot(gpus)),
        )
    atomic_json(output / "status.json", {"state": "loading", "updated_at": now()})
    model_path = Path(config["model_path"])
    check_model(model_path, source["hf_model_manifest"])
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if single or args.stage == "accuracy":
        torch.cuda.set_device(args.gpu)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    if not all(
        np.array_equal(v, [0.5] * 3)
        for v in (
            processor.image_processor.image_mean,
            processor.image_processor.image_std,
        )
    ):
        raise ValueError("Processor normalization differs")
    device_map = {
        key: int(v) if str(v).isdigit() else v
        for key, v in contract["model"]["device_map"].items()
    }
    model, loading = load_checkpoint(
        Qwen3_5ForConditionalGeneration, model_path, device_map
    )
    atomic_json(output / "checkpoint_loading.json", loading)
    atomic_json(output / "status.json", {"state": "parity", "updated_at": now()})
    return source, clips, pilot, processor, model, output, lock


def performance(config, context):
    source, _, pilot, processor, model, output, _ = context
    requested = performance_conditions(config)
    gpus = json_file(output / "contract.json")["gpu_indices"]
    modes = ("fixed_64", "direct_eos")
    root = Path(config["pilot_root"])
    reference = {
        (r["sequence_id"], r["condition"]): r
        for r in read_rows(root / "paired_direct_v2/predictions.jsonl")
    }
    records = (
        read_rows(output / "measurements.jsonl")
        if (output / "measurements.jsonl").exists()
        else []
    )
    keys = {
        (r["sequence_id"], r["condition"], r["mode"], r["kind"], r["repeat"])
        for r in records
    }
    if len(keys) != len(records):
        raise ValueError("Duplicate resumed performance record")
    id_reference = {
        (r["sequence_id"], r["condition"], r["mode"]): r["generated_ids"]
        for r in records
    }
    sync(gpus)
    gc.collect()
    for gpu in gpus:
        with torch.cuda.device(gpu):
            torch.cuda.empty_cache()
    resident = [torch.cuda.memory_allocated(gpu) / 2**30 for gpu in gpus]
    immutable_json(output / "resident.json", resident)
    atomic_json(output / "hardware.json", {"before": gpu_snapshot(gpus)})
    parity = {}
    for clip_index, clip in enumerate(pilot["clips"]):
        images, hashes = images_for_clip(root, clip)
        if hashes != reference[clip["sequence_id"], "full"]["frame_hashes"]:
            raise ValueError("Pilot images differ from the original baseline")
        parity[clip["sequence_id"]] = zero_parity(
            model,
            processor,
            images,
            source["direct_contract"]["prompt"],
            reference[clip["sequence_id"], "full"]["response"],
        )
        atomic_json(output / "parity.json", parity)
        schedule = []
        rng = random.Random(clip_index)
        for kind, count in (
            ("warmup", config["warmups"]),
            ("measured", config["repeats"]),
            ("flops", 1),
        ):
            for repeat in range(count):
                cases = [(condition, mode) for condition in requested for mode in modes]
                rng.shuffle(cases)
                schedule.extend(
                    (kind, repeat, condition, mode) for condition, mode in cases
                )
        for kind, repeat, condition, mode in schedule:
            key = (clip["sequence_id"], condition, mode, kind, repeat)
            if key in keys:
                continue
            gc.collect()
            record = request(
                model,
                processor,
                images,
                source["direct_contract"]["prompt"],
                condition,
                mode=mode,
                budget=64 if mode == "fixed_64" else 192,
                profile=kind == "flops",
                adapter=ToMeAdapter,
                flop_mapping=tome_flop_mapping,
                gpus=gpus,
            )
            reference_key = key[:3]
            if (
                id_reference.setdefault(reference_key, record["generated_ids"])
                != record["generated_ids"]
            ):
                raise ValueError(
                    f"Timed/repeated/profile output IDs differ: {key}; "
                    f"reference={id_reference[reference_key]}, actual={record['generated_ids']}"
                )
            if condition.startswith("tome_r"):
                validate_tome_counts(
                    record["token_counts"],
                    r=int(condition[6:]),
                    depth=len(model.model.visual.blocks),
                )
            if mode == "direct_eos":
                record["response"] = processor.tokenizer.decode(
                    record["generated_ids"], skip_special_tokens=True
                ).strip()
                if (
                    condition in ("full", "mesh_only_tokens")
                    and record["response"]
                    != reference[clip["sequence_id"], condition]["response"]
                ):
                    raise ValueError("Historical pilot baseline response differs")
            record.update(
                sequence_id=clip["sequence_id"],
                kind=kind,
                repeat=repeat,
                frame_hashes=hashes,
            )
            with (output / "measurements.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            records.append(record)
            keys.add(key)
            atomic_json(
                output / "status.json",
                {"state": "running", "records": len(records), "updated_at": now()},
            )
        for image in images:
            image.close()
        print(f"Performance {clip_index + 1}/5 completed", flush=True)
    audit_performance(
        records,
        [c["sequence_id"] for c in pilot["clips"]],
        requested,
        config["warmups"],
        config["repeats"],
        modes,
    )
    result = summarize(records, resident, conditions=requested, modes=modes)
    result.update(
        measurements_sha256=file_hash(output / "measurements.jsonl"),
        hardware_after=gpu_snapshot(gpus),
        gpu_indices=gpus,
        memory_convention=json_file(output / "contract.json")["performance"]["memory"],
    )
    atomic_json(output / "summary.json", result)
    if config.get("historical_performance_root"):
        result["historical_comparability"] = json_file(
            output / "historical_comparability.json"
        )
        atomic_json(output / "summary.json", result)
        atomic_json(
            output / "comparison_with_historical.json",
            combine_performance(config, result),
        )
    atomic_json(
        output / "status.json",
        {"state": "complete", "records": len(records), "completed_at": now()},
    )


@torch.inference_mode()
def accuracy(config, args, context):
    source, all_clips, _, processor, model, output, _ = context
    clips = [
        c for i, c in enumerate(all_clips) if i % args.workers == args.worker_index
    ]
    requested = accuracy_conditions(config)
    root = Path(config["source_root"])
    inventory = {
        r["path"]: r["sha256"]
        for r in json_file(root / "source_reference/frame_inventory.json")
    }
    baseline = {
        (r["sequence_id"], r["condition"]): r
        for r in read_rows(root / "four_conditions_v1/predictions.jsonl")
    }
    pairs = output / "pairs"
    pairs.mkdir(exist_ok=True)
    done, records = set(), []
    for path in pairs.glob("*.json"):
        clip = next((c for c in clips if c["sequence_id"] == path.stem), None)
        if clip is None:
            raise ValueError("Saved clip is outside this worker partition")
        rows = json_file(path)
        validate_coverage([clip], rows, requested)
        records.extend(rows)
        done.add(path.stem)
    checked = False
    started, initial = time.perf_counter(), len(done)
    for clip in clips:
        if clip["sequence_id"] in done:
            continue
        images, hashes = original_test_images(root, clip)
        for path, digest in hashes.items():
            if (
                inventory[str(Path(path).relative_to(root / "source_artifacts"))]
                != digest
            ):
                raise ValueError("Source frame hash differs")
        if not checked:
            receipt = zero_parity(
                model,
                processor,
                images,
                source["direct_contract"]["prompt"],
                baseline[clip["sequence_id"], "full"]["response"],
            )
            atomic_json(
                output / "parity.json", {"sequence_id": clip["sequence_id"], **receipt}
            )
            checked = True
        vision = model.model.visual
        pair = []
        for condition in requested:
            torch.cuda.synchronize(args.gpu)
            start = time.perf_counter()
            processed, crop_metadata = (
                crop_mesh_images(images)
                if condition == "cropped_input"
                else (images, None)
            )
            inputs = process_images(
                processor, model, processed, source["direct_contract"]["prompt"]
            )
            plan = ToMeAdapter.prepare(
                vision, inputs["pixel_values"], inputs["image_grid_thw"], condition
            )
            features = ToMeAdapter.vision(
                vision, inputs["pixel_values"], inputs["image_grid_thw"], plan
            )
            counts = plan.counts()
            if condition.startswith("tome_r"):
                validate_tome_counts(counts, r=plan.r, depth=len(vision.blocks))
            prepared, next_position, keep = ToMeAdapter.language(
                model, inputs, features, plan
            )
            ids, logits = greedy_from_embeds(
                model, prepared, next_position, max_new_tokens=192
            )
            torch.cuda.synchronize(args.gpu)
            response = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            parsed = parse_response(response, source["action_labels"])
            eos = model.generation_config.eos_token_id
            eos = {eos} if isinstance(eos, int) else set(eos)
            pair.append(
                {
                    "sequence_id": clip["sequence_id"],
                    "action_id": clip["action_id"],
                    "action": clip["action"],
                    "condition": condition,
                    "response": response,
                    **parsed,
                    "correct": parsed["parsed_label"] == clip["action"],
                    "source_frame_indices": clip["frame_indices"],
                    "frame_hashes": hashes,
                    "crop_metadata": crop_metadata,
                    "image_grid_thw": inputs["image_grid_thw"].tolist(),
                    "token_counts": counts,
                    "language_prefix_length": int(keep.sum()),
                    "generated_ids": ids,
                    "generated_tokens": len(ids),
                    "ended_with_eos": ids[-1] in eos,
                    "elapsed_seconds": time.perf_counter() - start,
                    "completed_at": now(),
                }
            )
            if condition == "cropped_input":
                for image in processed:
                    image.close()
            del plan, features, prepared, logits, keep, inputs
        atomic_json(pairs / f"{clip['sequence_id']}.json", pair)
        records.extend(pair)
        done.add(clip["sequence_id"])
        for image in images:
            image.close()
        rate = (len(done) - initial) / (time.perf_counter() - started)
        atomic_json(
            output / "status.json",
            {
                "state": "running",
                "completed_clips": len(done),
                "total_clips": len(clips),
                "predictions": len(records),
                "estimated_remaining_seconds": (len(clips) - len(done)) / rate,
                "updated_at": now(),
            },
        )
        if len(done) % 25 == 0:
            gc.collect()
            print(
                f"Accuracy worker {args.worker_index}: {len(done)}/{len(clips)}",
                flush=True,
            )
    validate_coverage(clips, records, requested)
    (output / "predictions.jsonl").write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in sorted(records, key=lambda r: (r["sequence_id"], r["condition"]))
        )
    )
    atomic_json(
        output / "status.json",
        {
            "state": "complete",
            "completed_clips": len(done),
            "total_clips": len(clips),
            "predictions": len(records),
            "completed_at": now(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("performance", "accuracy"), required=True)
    parser.add_argument("--gpu", type=int, choices=(0, 1), default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--worker-index", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.worker_index < args.workers:
        raise ValueError("Invalid partition")
    config = json_file(args.config)
    try:
        context = load_context(config, args)
        if args.stage == "performance":
            performance(config, context)
        else:
            accuracy(config, args, context)
    except Exception as error:
        folder = (
            "performance"
            if args.stage == "performance"
            else f"accuracy_worker_{args.worker_index}"
        )
        atomic_json(
            Path(config["output_root"]) / folder / "status.json",
            {"state": "failed", "error": repr(error), "updated_at": now()},
        )
        raise


if __name__ == "__main__":
    main()
