"""Fresh full/crop Direct accuracy repeats with pinned Qwen3.5 model sizes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np
import torch

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    validate_manifest,
)
from motion_understanding.inference.qwen_mesh_token_conditions import (
    PROTOCOL,
    crop_mesh_images,
    prepare_condition,
    condition_vision_features,
    condition_language_input,
)
from motion_understanding.inference.qwen_mesh_token_drop import greedy_from_embeds
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from evaluate_ntu_mesh_token_drop_full import original_test_images
from run_ntu_mesh_token_drop import check_model, parse_response


FULL_CROP = ("full", "cropped_input")


def now():
    return datetime.now(timezone.utc).isoformat()


def process_images(processor, model, images, prompt):
    message = [
        {
            "role": "user",
            "content": [{"type": "image"} for _ in images]
            + [{"type": "text", "text": prompt}],
        }
    ]
    text = processor.apply_chat_template(
        message, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(
        text=[text],
        images=images,
        return_tensors="pt",
        min_pixels=4096,
        max_pixels=200704,
        return_mm_token_type_ids=True,
    )
    device = model.get_input_embeddings().weight.device
    return {
        key: value.to(device)
        for key, value in inputs.items()
        if isinstance(value, torch.Tensor)
    }


@torch.inference_mode()
def native_parity(model, processor, images, prompt, expected=None):
    inputs = process_images(processor, model, images, prompt)
    vision = model.model.visual
    pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
    plan = prepare_condition(vision, pixels, grid, "full")
    features = condition_vision_features(vision, pixels, grid, plan)
    native = torch.cat(
        model.get_image_features(pixels, grid, return_dict=True).pooler_output
    )
    torch.testing.assert_close(features, native, rtol=0, atol=0)
    prepared, next_position, _ = condition_language_input(model, inputs, features, plan)
    a = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1]
    b = model(**prepared, use_cache=False, logits_to_keep=1).logits[:, -1]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    ids, _ = greedy_from_embeds(model, prepared, next_position, max_new_tokens=192)
    native_ids = model.generate(
        **inputs, do_sample=False, max_new_tokens=192, use_cache=True, logits_to_keep=1
    )[0, inputs["input_ids"].shape[1] :].tolist()
    if ids != native_ids:
        raise ValueError("Native generation parity failed")
    response = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
    if expected is not None and response != expected:
        raise ValueError("Saved full baseline differs on this host/runtime")
    return {
        "native_vision_exact": True,
        "prefill_logits_max_abs_error": float((a - b).abs().max()),
        "native_generation_exact": True,
        "baseline_response_exact": expected is not None,
        "image_grid_thw": grid.tolist(),
        "response": response,
    }


@torch.inference_mode()
def run(args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    if args.workers < 1 or not 0 <= args.worker_index < args.workers:
        raise ValueError("Invalid worker partition")
    output = args.output_root / args.run_name
    args.output_root.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=args.resume)
    lock = (output / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    uuid = subprocess.check_output(
        [
            "nvidia-smi",
            "--id",
            str(args.gpu),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    active = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    if any(row.split(",")[0].strip() == uuid for row in active.splitlines()):
        raise RuntimeError("Preserve existing GPU jobs: selected GPU is occupied")
    source = json.loads((args.root / "source_contract.json").read_text())
    manifest_path = Path(source["source_manifest"])
    if file_hash(manifest_path) != source["source_manifest_sha256"]:
        raise ValueError("Source manifest changed")
    all_clips = validate_manifest(json.loads(manifest_path.read_text()))
    pilot = json.loads((args.pilot_root / "source_contract.json").read_text())
    if args.pilot:
        all_clips = pilot["clips"]
    clips = [
        c for i, c in enumerate(all_clips) if i % args.workers == args.worker_index
    ]
    previous = json.loads(
        (args.pilot_root / "paired_direct_v2" / "contract.json").read_text()
    )
    prompt = source["direct_contract"]["prompt"]
    if prompt != previous["prompt"]:
        raise ValueError("Direct prompt changed")
    inventory_path = args.root / "source_reference" / "frame_inventory.json"
    if file_hash(inventory_path) != source["inventory_sha256"]:
        raise ValueError("Source inventory changed")
    inventory = {r["path"]: r for r in json.loads(inventory_path.read_text())}
    baseline_file = args.root / "paired_full_v1" / "predictions.jsonl"
    baseline = {
        (r["sequence_id"], r["condition"]): r
        for r in map(json.loads, baseline_file.read_text().splitlines())
    }
    code_files = [
        Path(__file__),
        Path("scripts/evaluate_ntu_mesh_token_drop_full.py"),
        Path("scripts/run_ntu_mesh_token_drop.py"),
    ]
    for name in (
        "qwen_mesh_token_drop",
        "qwen_mesh_token_conditions",
        "ntu_mesh_token_drop_evaluation",
    ):
        module = __import__(
            f"motion_understanding.inference.{name}", fromlist=["__file__"]
        )
        code_files.append(Path(module.__file__))
    model_manifest = json.loads(args.model_manifest.read_text())
    if model_manifest["repo"] not in {
        f"Qwen/Qwen3.5-{size}" for size in ("9B", "4B", "2B")
    }:
        raise ValueError("Unexpected model checkpoint")
    code_files.append(Path("scripts/evaluate_ntu_mesh_token_conditions.py"))
    contract = {
        "model": {
            "repo": model_manifest["repo"],
            "revision": model_manifest["revision"],
            "dtype": "bf16",
            "attention": "sdpa",
            "device_map": {"": args.gpu},
        },
        "model_manifest": model_manifest,
        "input": previous["input"],
        "generation": previous["generation"],
        "condition_protocol": {
            "cropped_input": PROTOCOL["cropped_input"],
            "full": "unchanged original twelve images and native positions; no token dropping",
        },
        "conditions": FULL_CROP,
        "source_manifest_sha256": source["source_manifest_sha256"],
        "frame_inventory_sha256": source["inventory_sha256"],
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "historical_full_predictions_sha256": file_hash(baseline_file),
        "fresh_inference": True,
        "worker": {
            "index": args.worker_index,
            "count": args.workers,
            "partition": "original manifest index modulo worker count",
            "global_clips": len(all_clips),
        },
        "scope": "five-clip diagnostic"
        if args.pilot
        else "original official-valid NTU60 48/12 cross-subject held-out test",
        "total_clips": len(clips),
        "total_predictions": len(clips) * len(FULL_CROP),
        "failures": "errors stop run; invalid responses remain incorrect; no inference retries or added exclusions",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "code_sha256": {str(path.resolve()): file_hash(path) for path in code_files},
    }
    if args.resume:
        if json.loads((output / "contract.json").read_text()) != json.loads(
            json.dumps(contract)
        ):
            raise ValueError("Resume contract differs")
    else:
        atomic_json(output / "contract.json", contract)
        atomic_json(
            output / "launch.json",
            {"created_at": now(), "command": shlex.join([sys.executable, *sys.argv])},
        )
    snapshot = output / "code_snapshots"
    snapshot.mkdir(exist_ok=True)
    for path in code_files:
        target = snapshot / path.name
        if target.exists() and file_hash(target) != file_hash(path):
            raise ValueError("Execution code snapshot differs")
        target.write_bytes(path.read_bytes())
    pairs = output / "pairs"
    pairs.mkdir(exist_ok=True)
    wanted = {c["sequence_id"] for c in clips}
    records, done = [], set()
    for path in pairs.glob("*.json"):
        pair = json.loads(path.read_text())
        if (
            len(pair) != 2
            or {r["condition"] for r in pair} != set(FULL_CROP)
            or {r["sequence_id"] for r in pair} != {path.stem}
            or path.stem not in wanted
        ):
            raise ValueError("Invalid saved pair")
        records.extend(pair)
        done.add(path.stem)
    atomic_json(
        output / "status.json",
        {"state": "loading", "completed_clips": len(done), "total_clips": len(clips)},
    )
    check_model(args.model_path, model_manifest)
    torch.set_num_threads(4)
    torch.cuda.set_device(args.gpu)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    if not (
        np.array_equal(processor.image_processor.image_mean, [0.5] * 3)
        and np.array_equal(processor.image_processor.image_std, [0.5] * 3)
    ):
        raise ValueError("Unexpected processor normalization")
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model_path,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": args.gpu},
        )
        .eval()
        .requires_grad_(False)
    )
    vision = model.model.visual
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    started, start_count = time.perf_counter(), len(done)
    checked = False
    for clip in clips:
        if clip["sequence_id"] in done:
            continue
        images, hashes = original_test_images(args.root, clip)
        for path, digest in hashes.items():
            relative = str(Path(path).relative_to(args.root / "source_artifacts"))
            if inventory[relative]["sha256"] != digest:
                raise ValueError(f"Frame checksum differs: {path}")
        if not checked:
            parity = native_parity(
                model,
                processor,
                images,
                prompt,
            )
            parity["historical_9b_response_exact"] = (
                parity["response"] == baseline[clip["sequence_id"], "full"]["response"]
                if model_manifest["repo"].endswith("9B")
                else None
            )
            crops, _ = crop_mesh_images(images)
            crop_parity = native_parity(model, processor, crops, prompt)
            for image in crops:
                image.close()
            atomic_json(
                output / "parity.json",
                {
                    "sequence_id": clip["sequence_id"],
                    "original": parity,
                    "cropped": crop_parity,
                },
            )
            print(
                "Real native vision/logit/generation parity passed for full and crop",
                flush=True,
            )
            checked = True
        pair = []
        for condition in FULL_CROP:
            torch.cuda.synchronize(args.gpu)
            start = time.perf_counter()
            processed, crop_meta = (
                crop_mesh_images(images)
                if condition == "cropped_input"
                else (images, None)
            )
            inputs = process_images(processor, model, processed, prompt)
            pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
            plan = prepare_condition(vision, pixels, grid, condition)
            features = condition_vision_features(vision, pixels, grid, plan)
            prepared, next_position, keep = condition_language_input(
                model, inputs, features, plan
            )
            ids, logits = greedy_from_embeds(
                model, prepared, next_position, max_new_tokens=192
            )
            torch.cuda.synchronize(args.gpu)
            response = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            parsed = parse_response(response, source["action_labels"])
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
                    "crop_metadata": crop_meta,
                    "image_grid_thw": grid.tolist(),
                    "token_counts": plan.counts(),
                    "language_prefix_length": int(keep.sum()),
                    "generated_ids": ids,
                    "generated_tokens": len(ids),
                    "ended_with_eos": ids[-1] in eos_ids,
                    "elapsed_seconds": time.perf_counter() - start,
                    "completed_at": now(),
                }
            )
            if condition == "cropped_input":
                for image in processed:
                    image.close()
            del inputs, pixels, grid, plan, features, prepared, logits, keep
        atomic_json(pairs / f"{clip['sequence_id']}.json", pair)
        records.extend(pair)
        done.add(clip["sequence_id"])
        for image in images:
            image.close()
        if len(done) % 25 == 0:
            gc.collect()
        elapsed = time.perf_counter() - started
        rate = (len(done) - start_count) / elapsed
        status = {
            "state": "running",
            "completed_clips": len(done),
            "total_clips": len(clips),
            "predictions": len(records),
            "updated_at": now(),
            "estimated_remaining_seconds": (len(clips) - len(done)) / rate,
        }
        atomic_json(output / "status.json", status)
        if len(done) % 25 == 0 or len(done) == start_count + 1:
            print(json.dumps(status), flush=True)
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
    print("COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=(0, 1), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
