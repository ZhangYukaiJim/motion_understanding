"""Paired Qwen3.5 accuracy on the original NTU60 48/12 cross-subject test set."""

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
from PIL import Image
import torch

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    paired_summary,
    validate_manifest,
    select_test_mesh_groups,
)
from motion_understanding.inference.qwen_mesh_token_drop import (
    selected_vision_features,
    build_selected_language_input,
    greedy_from_embeds,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from run_ntu_mesh_token_drop import check_model, parse_response


def original_test_images(root, clip):
    """Verified historical mesh renders can legitimately reach the image border."""
    files = [
        root
        / "source_artifacts"
        / Path(frame["condition_paths"]["mesh_only"]).relative_to(
            "/data/yzhanghe/ntu_rgbd_60_full_benchmark"
        )
        for frame in clip["frames"]
    ]
    images = [Image.open(path).convert("RGB") for path in files]
    if len(images) != 12:
        raise ValueError("Historical Direct requires exactly twelve frames")
    return images, {str(path): file_hash(path) for path in files}


def now():
    return datetime.now(timezone.utc).isoformat()


SYNC_GPUS = (0, 1)


def sync():
    for gpu in SYNC_GPUS:
        torch.cuda.synchronize(gpu)


@torch.inference_mode()
def run(args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    global SYNC_GPUS
    if args.workers < 1 or not 0 <= args.worker_index < args.workers:
        raise ValueError("Invalid worker index/count")
    SYNC_GPUS = (args.gpu,) if args.gpu is not None else (0, 1)
    source = json.loads((args.root / "source_contract.json").read_text())
    manifest_file = Path(source["source_manifest"])
    if file_hash(manifest_file) != source["source_manifest_sha256"]:
        raise ValueError("Source test manifest changed")
    all_clips = validate_manifest(json.loads(manifest_file.read_text()))
    clips = [
        clip
        for i, clip in enumerate(all_clips)
        if i % args.workers == args.worker_index
    ]
    pilot_contract = json.loads(
        (args.pilot_root / "paired_direct_v2" / "contract.json").read_text()
    )
    pilot_rows = [
        json.loads(line)
        for line in (args.pilot_root / "paired_direct_v2" / "predictions.jsonl")
        .read_text()
        .splitlines()
    ]
    pilot = {(r["sequence_id"], r["condition"]): r for r in pilot_rows}
    inventory_path = args.root / "source_reference" / "frame_inventory.json"
    if file_hash(inventory_path) != source["inventory_sha256"]:
        raise ValueError("Input checksum inventory changed")
    inventory = {r["path"]: r for r in json.loads(inventory_path.read_text())}
    prompt = source["direct_contract"]["prompt"]
    if prompt != pilot_contract["prompt"]:
        raise ValueError("Full benchmark must keep the measured Direct prompt")
    output = args.root / args.run_name
    output.mkdir(exist_ok=args.resume)
    lock = (output / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpu_filter = ["--id", str(args.gpu)] if args.gpu is not None else []
    uuids = set(
        subprocess.check_output(
            ["nvidia-smi", *gpu_filter, "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
        ).splitlines()
    )
    compute = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    active = [row for row in compute.splitlines() if row.split(",")[0].strip() in uuids]
    if active:
        raise RuntimeError(
            f"Preserve existing GPU jobs; compute PIDs are active: {active}"
        )
    torch.set_num_threads(4)
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    code_files = [Path(__file__), Path("scripts/run_ntu_mesh_token_drop.py")]
    for name in ("qwen_mesh_token_drop", "ntu_mesh_token_drop_evaluation"):
        module = __import__(
            f"motion_understanding.inference.{name}", fromlist=["__file__"]
        )
        code_files.append(Path(module.__file__))
    placement = (
        {"": args.gpu}
        if args.gpu is not None
        else {
            key: int(value) if value.isdigit() else value
            for key, value in pilot_contract["model"]["device_map"].items()
        }
    )
    contract = {
        "model": {**pilot_contract["model"], "device_map": placement},
        "input": pilot_contract["input"],
        "generation": pilot_contract["generation"],
        "drop": {
            **pilot_contract["drop"],
            "black_frames": "zero retained visual tokens; preserve original boundary text and spatial coordinates; no exclusions or background anchors",
        },
        "source_contract_sha256": file_hash(args.root / "source_contract.json"),
        "source_manifest_sha256": source["source_manifest_sha256"],
        "frame_inventory_sha256": source["inventory_sha256"],
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "split": "NTU60 48/12 held-out actions, original official-valid cross-subject test",
        "total_clips": len(clips),
        "total_predictions": 2 * len(clips),
        "worker": {
            "index": args.worker_index,
            "count": args.workers,
            "partition": "original manifest index modulo worker count",
            "global_clips": len(all_clips),
        },
        "historical_reference": {
            "backend": "Ollama Q4_K_M",
            "correct": 2434,
            "total": 3291,
            "accuracy": 2434 / 3291,
            "scope": "reference, not the paired BF16 baseline",
        },
        "failures": "model errors stop the run; invalid output labels count as incorrect; no extra exclusions/retries",
        "resume": "atomic per-clip pairs; require identical input/model/prompt/code/runtime contract",
        "seed_pairs_from": args.seed_pairs_from,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "code_sha256": {str(path.resolve()): file_hash(path) for path in code_files},
    }
    contract_path = output / "contract.json"
    if args.resume:
        saved = json.loads(contract_path.read_text())
        if saved != contract:
            raise ValueError("Refuse resume with a changed experiment contract")
    else:
        atomic_json(contract_path, contract)
        atomic_json(
            output / "launch.json",
            {"created_at": now(), "command": shlex.join([sys.executable, *sys.argv])},
        )
    pairs_dir = output / "pairs"
    pairs_dir.mkdir(exist_ok=True)
    records = []
    done = set()
    wanted = {c["sequence_id"]: c for c in clips}
    if args.seed_pairs_from and not args.resume:
        previous_dir = args.root / args.seed_pairs_from
        previous_contract_path = previous_dir / "contract.json"
        old = json.loads(previous_contract_path.read_text())
        stable_keys = (
            "model",
            "input",
            "generation",
            "drop",
            "source_contract_sha256",
            "source_manifest_sha256",
            "frame_inventory_sha256",
            "prompt_sha256",
            "worker",
            "torch",
            "transformers",
        )
        if any(old[key] != contract[key] for key in stable_keys):
            raise ValueError("Imported pairs differ in experiment semantics")
        old_core = {
            Path(p).name: digest
            for p, digest in old["code_sha256"].items()
            if Path(p).name != Path(__file__).name
        }
        new_core = {
            Path(p).name: digest
            for p, digest in contract["code_sha256"].items()
            if Path(p).name != Path(__file__).name
        }
        if old_core != new_core:
            raise ValueError("Imported pairs differ in model/pruning/parser code")
        receipt = {
            "previous_contract_sha256": file_hash(previous_contract_path),
            "reason": "reader fix for verified mesh touching image borders; inference code unchanged",
            "previous_contract": old,
            "imported_pairs": [],
        }
        for path in sorted((previous_dir / "pairs").glob("*.json")):
            pair = json.loads(path.read_text())
            for row in pair:
                row["imported_from"] = {
                    "file_sha256": file_hash(path),
                    "contract_sha256": file_hash(previous_contract_path),
                }
            atomic_json(pairs_dir / path.name, pair)
            receipt["imported_pairs"].append(path.name)
        atomic_json(output / "import_receipt.json", receipt)
    for path in sorted(pairs_dir.glob("*.json")):
        pair = json.loads(path.read_text())
        if (
            len(pair) != 2
            or {r["condition"] for r in pair} != {"full", "mesh_only_tokens"}
            or {r["sequence_id"] for r in pair} != {path.stem}
            or path.stem not in wanted
        ):
            raise ValueError(f"Invalid saved pair: {path}")
        records.extend(pair)
        done.add(path.stem)
    atomic_json(
        output / "status.json",
        {"state": "loading", "completed_clips": len(done), "total_clips": len(clips)},
    )
    check_model(args.model_path, source["hf_model_manifest"])
    print("Pinned model checksums passed", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    if not (
        np.array_equal(processor.image_processor.image_mean, [0.5] * 3)
        and np.array_equal(processor.image_processor.image_std, [0.5] * 3)
    ):
        raise ValueError("Mesh occupancy requires the native 0.5 mean/std")
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model_path,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=placement,
        )
        .eval()
        .requires_grad_(False)
    )
    device = model.get_input_embeddings().weight.device
    vision = model.model.visual
    vision_device = next(vision.parameters()).device
    start = time.perf_counter()
    starting_count = len(done)
    parity_checked = False
    for clip in clips:
        if clip["sequence_id"] in done:
            continue
        images, hashes = original_test_images(args.root, clip)
        for name, digest in hashes.items():
            relative = str(Path(name).relative_to(args.root / "source_artifacts"))
            if digest != inventory[relative]["sha256"]:
                raise ValueError(f"Test frame changed: {name}")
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
        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }
        pixels, grid = (
            inputs["pixel_values"].to(vision_device),
            inputs["image_grid_thw"].to(vision_device),
        )
        pair = []
        for condition in ("full", "mesh_only_tokens"):
            sync()
            case_start = time.perf_counter()
            selection = select_test_mesh_groups(
                pixels,
                grid,
                drop=condition != "full",
                merge=vision.spatial_merge_size,
                channels=vision.config.in_channels,
                temporal=vision.config.temporal_patch_size,
                patch=vision.config.patch_size,
            )
            features = selected_vision_features(vision, pixels, grid, selection)
            prepared, next_position, sequence_keep = build_selected_language_input(
                model, inputs, features, selection
            )
            parity = None
            if condition == "full" and not parity_checked:
                native = model.get_image_features(
                    inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True
                )
                native_features = torch.cat(native.pooler_output)
                torch.testing.assert_close(
                    features.to(native_features), native_features, rtol=0, atol=0
                )
                native_logits = model(
                    **inputs, logits_to_keep=1, use_cache=False
                ).logits[:, -1]
                selected_logits = model(
                    **prepared, logits_to_keep=1, use_cache=False
                ).logits[:, -1]
                torch.testing.assert_close(
                    native_logits, selected_logits, atol=0.02, rtol=0.01
                )
                parity = {
                    "native_vision_exact": True,
                    "prefill_logits_max_abs_error": float(
                        (native_logits - selected_logits).abs().max()
                    ),
                }
                del native, native_features, native_logits, selected_logits
            ids, logits = greedy_from_embeds(
                model, prepared, next_position, max_new_tokens=192
            )
            if condition == "full" and not parity_checked:
                native_ids = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=192,
                    use_cache=True,
                    logits_to_keep=1,
                )[0, inputs["input_ids"].shape[1] :].tolist()
                if ids != native_ids:
                    raise ValueError("Full path differs from native generation")
                parity["native_generation_tokens_exact"] = True
                parity_checked = True
                print(
                    "Real all-keep vision/prefill/generation parity passed", flush=True
                )
            sync()
            elapsed = time.perf_counter() - case_start
            response = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            parsed = parse_response(response, source["action_labels"])
            eos = model.generation_config.eos_token_id
            eos_ids = {eos} if isinstance(eos, int) else set(eos)
            record = {
                "sequence_id": clip["sequence_id"],
                "action_id": clip["action_id"],
                "action": clip["action"],
                "condition": condition,
                "response": response,
                **parsed,
                "correct": parsed["parsed_label"] == clip["action"],
                "source_frame_indices": clip["frame_indices"],
                "frame_hashes": hashes,
                "token_counts": selection.counts(),
                "language_prefix_length": int(sequence_keep.sum()),
                "generated_tokens": len(ids),
                "ended_with_eos": ids[-1] in eos_ids,
                "elapsed_seconds_including_first_parity": elapsed,
                "parity": parity,
                "completed_at": now(),
            }
            if (clip["sequence_id"], condition) in pilot:
                if response != pilot[clip["sequence_id"], condition]["response"]:
                    raise ValueError(
                        "Full benchmark differs from the five-clip pilot on an overlapping clip"
                    )
                record["pilot_response_exact"] = True
            pair.append(record)
            del features, prepared, logits, selection, sequence_keep
        atomic_json(pairs_dir / f"{clip['sequence_id']}.json", pair)
        records.extend(pair)
        done.add(clip["sequence_id"])
        for image in images:
            image.close()
        del images, inputs, pixels, grid, pair
        if len(done) % 25 == 0:
            gc.collect()
        elapsed = time.perf_counter() - start
        rate = (len(done) - starting_count) / elapsed
        partial = {
            "state": "running",
            "completed_clips": len(done),
            "total_clips": len(clips),
            "predictions": len(records),
            "updated_at": now(),
            "elapsed_this_launch_seconds": elapsed,
            "clips_per_second_this_launch": rate,
            "estimated_remaining_seconds": (len(clips) - len(done)) / rate,
            "conditions_so_far": {
                condition: {
                    "correct": sum(
                        r["correct"] for r in records if r["condition"] == condition
                    ),
                    "total": len(done),
                }
                for condition in ("full", "mesh_only_tokens")
            },
        }
        atomic_json(output / "status.json", partial)
        if len(done) % 25 == 0 or len(done) == starting_count + 1:
            print(json.dumps(partial), flush=True)
    summary = paired_summary(clips, records)
    summary["scope"] = (
        "worker partition; aggregate all workers for the complete official test result"
    )
    summary["worker"] = contract["worker"]
    summary["historical_reference"] = contract["historical_reference"]
    summary["elapsed_this_launch_seconds"] = time.perf_counter() - start
    summary["contract_sha256"] = file_hash(contract_path)
    ordered = sorted(records, key=lambda r: (r["sequence_id"], r["condition"]))
    temporary = output / "predictions.jsonl.partial"
    temporary.write_text("".join(json.dumps(row) + "\n" for row in ordered))
    temporary.replace(output / "predictions.jsonl")
    atomic_json(output / "summary.json", summary)
    atomic_json(
        output / "status.json",
        {
            "state": "complete",
            "completed_clips": len(clips),
            "predictions": len(records),
            "completed_at": now(),
        },
    )
    print(
        "COMPLETE "
        + json.dumps(
            {"conditions": summary["conditions"], "paired": summary["paired"]}
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--run-name", default="paired_full_v1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--seed-pairs-from",
        help="Reuse completed pairs after a verified data-reader-only fix",
    )
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
