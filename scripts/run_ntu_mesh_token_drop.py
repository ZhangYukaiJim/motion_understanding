"""Five-clip paired Direct classification with native Qwen mesh-token dropping."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

from motion_understanding.inference.qwen_mesh_token_drop import (
    select_mesh_groups,
    selected_vision_features,
    build_selected_language_input,
    greedy_from_embeds,
)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


def parse_response(text, labels):
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        payload = json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        payload = {}
    candidate = payload.get("label")
    label = next(
        (
            name
            for name in labels
            if isinstance(candidate, str)
            and candidate.strip().casefold() == name.casefold()
        ),
        None,
    )
    return {
        "parsed_label": label,
        "evidence": payload.get("evidence"),
        "valid_json": isinstance(candidate, str)
        and isinstance(payload.get("evidence"), str),
    }


def check_model(path, manifest):
    for item in manifest["files"]:
        file = path / item["path"]
        if (
            not file.is_file()
            or file.stat().st_size != item["size"]
            or file_hash(file) != item["sha256"]
        ):
            raise ValueError(f"Pinned model checkpoint mismatch: {file}")


def images_for_clip(root, clip):
    files = [
        root
        / "source_artifacts"
        / Path(frame["condition_paths"]["mesh_only"]).relative_to(
            "/data/yzhanghe/ntu_rgbd_60_full_benchmark"
        )
        for frame in clip["frames"]
    ]
    images = [Image.open(file).convert("RGB") for file in files]
    if len(images) != 12:
        raise ValueError("Historical Direct setup requires exactly twelve frames")
    for image in images:
        pixels = np.asarray(image)
        border = np.concatenate(
            (pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]), axis=0
        )
        if (border.max(-1) > 0).mean() > 0.02:
            raise ValueError(
                "Expected historical mesh-only renders on a black background"
            )
    return images, {str(file): file_hash(file) for file in files}


@torch.inference_mode()
def run(args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    source = json.loads((args.root / "source_contract.json").read_text())
    if (
        len(source["clips"]) != 5
        or len({x["sequence_id"] for x in source["clips"]}) != 5
    ):
        raise ValueError("This experiment is scoped to five distinct clips")
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if active:
        raise RuntimeError(
            f"Preserve existing GPU jobs; compute PIDs are active: {active}"
        )
    output = args.root / args.run_name
    output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_model(args.model_path, source["hf_model_manifest"])
    print("Pinned checkpoint checksums passed", flush=True)
    processor = AutoProcessor.from_pretrained(
        args.model_path, local_files_only=True, trust_remote_code=False
    )
    if (
        not np.array_equal(processor.image_processor.image_mean, [0.5] * 3)
        or not np.array_equal(processor.image_processor.image_std, [0.5] * 3)
    ):
        raise ValueError("Foreground token test requires native Qwen 0.5 mean/std")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory={0: "16GiB", 1: "18GiB"},
    )
    model.eval().requires_grad_(False)
    device = model.get_input_embeddings().weight.device
    vision = model.model.visual
    vision_device = next(vision.parameters()).device
    prompt = source["direct_contract"]["prompt"]
    records = []
    contract = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "source_contract_sha256": file_hash(args.root / "source_contract.json"),
        "model": {
            "repo": source["hf_model_manifest"]["repo"],
            "revision": source["hf_model_manifest"]["revision"],
            "dtype": "bf16",
            "device_map": {
                key: str(value) for key, value in model.hf_device_map.items()
            },
        },
        "historical_reference": {
            "accuracy": 2434 / 3291,
            "backend": "Ollama Q4_K_M",
            "identity": source["historical_identity"],
        },
        "prompt": prompt,
        "prompt_sha256": __import__("hashlib").sha256(prompt.encode()).hexdigest(),
        "input": {
            "type": "twelve chronological images, as historical Direct",
            "max_pixels_per_image": args.max_pixels,
            "min_pixels": 4096,
            "image_temporal_patch": "each image duplicated by native processor; not video pairing",
        },
        "generation": {"thinking": False, "do_sample": False, "max_new_tokens": 192},
        "drop": {
            "stage": "before vision block zero",
            "unit": "complete native 2x2 merger groups",
            "criterion": "retain any normalized pixel > -1+1e-6",
            "positions": "original spatial positions in vision and language M-RoPE",
            "crop": False,
            "random_fallback": False,
        },
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "scope": "five-clip diagnostic, not reproduction of the full 73.96% benchmark",
        "code_sha256": {
            str(path): file_hash(path)
            for path in [
                Path(__file__),
                Path(
                    __import__(
                        "motion_understanding.inference.qwen_mesh_token_drop",
                        fromlist=["__file__"],
                    ).__file__
                ),
            ]
        },
    }
    atomic_json(output / "contract.json", contract)
    atomic_json(
        output / "status.json", {"state": "running", "completed": 0, "expected": 10}
    )
    eos_ids = model.generation_config.eos_token_id
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
    for clip_index, clip in enumerate(source["clips"]):
        images, frame_hashes = images_for_clip(args.root, clip)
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
            max_pixels=args.max_pixels,
            return_mm_token_type_ids=True,
        )
        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }
        # Test occupancy in processor FP32, preserving small antialiased pixels.
        # The native patch embedding casts values to its BF16 weight dtype.
        pixels, grid = (
            inputs["pixel_values"].to(vision_device),
            inputs["image_grid_thw"].to(vision_device),
        )
        for condition in ("full", "mesh_only_tokens"):
            for gpu in (0, 1):
                torch.cuda.reset_peak_memory_stats(gpu)
                torch.cuda.synchronize(gpu)
            start = time.perf_counter()
            selection = select_mesh_groups(
                pixels,
                grid,
                drop=condition != "full",
                merge=vision.spatial_merge_size,
                channels=vision.config.in_channels,
                temporal=vision.config.temporal_patch_size,
                patch=vision.config.patch_size,
            )
            if condition != "full":
                mask_dir = output / "token_masks"
                mask_dir.mkdir(exist_ok=True)
                np.savez_compressed(
                    mask_dir / f"{clip['sequence_id']}.npz",
                    patch_keep=selection.patch_keep.cpu().numpy(),
                    merged_keep=selection.merged_keep.cpu().numpy(),
                    grid_thw=grid.cpu().numpy(),
                )
            features = selected_vision_features(vision, pixels, grid, selection)
            prepared, next_position, sequence_keep = build_selected_language_input(
                model, inputs, features, selection
            )
            # A real all-keep comparison guards against pruning-adapter artifacts.
            parity = None
            if clip_index == 0 and condition == "full":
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
                    selected_logits, native_logits, atol=0.02, rtol=0.01
                )
                parity = {
                    "native_vision_exact": True,
                    "prefill_logits_max_abs_error": float(
                        (selected_logits - native_logits).abs().max()
                    ),
                    "native_prefill_argmax_equal": bool(
                        selected_logits.argmax(-1) == native_logits.argmax(-1)
                    ),
                }
                print("All-keep native vision and prefill parity passed", flush=True)
            ids, _ = greedy_from_embeds(
                model, prepared, next_position, max_new_tokens=192
            )
            if clip_index == 0 and condition == "full":
                native_result = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=192,
                    use_cache=True,
                    logits_to_keep=1,
                )
                native_ids = native_result[0, inputs["input_ids"].shape[1] :].tolist()
                if native_ids != ids:
                    raise ValueError(
                        "All-keep greedy decode differs from native generation"
                    )
                parity["native_generation_tokens_exact"] = True
                print("All-keep generation token parity passed", flush=True)
            for gpu in (0, 1):
                torch.cuda.synchronize(gpu)
            elapsed = time.perf_counter() - start
            response = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            parsed = parse_response(response, source["action_labels"])
            record = {
                "sequence_id": clip["sequence_id"],
                "action": clip["action"],
                "condition": condition,
                "response": response,
                **parsed,
                "correct": parsed["parsed_label"] == clip["action"],
                "source_frame_indices": clip["frame_indices"],
                "frame_hashes": frame_hashes,
                "token_counts": selection.counts(),
                "image_grid_thw": grid.tolist(),
                "language_prefix_length": int(sequence_keep.sum()),
                "generated_tokens": len(ids),
                "ended_with_eos": bool(ids and ids[-1] in eos_ids),
                "elapsed_seconds_including_parity": elapsed,
                "peak_allocated_gib": [
                    torch.cuda.max_memory_allocated(gpu) / 2**30 for gpu in (0, 1)
                ],
                "parity": parity,
            }
            with (output / "predictions.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
            records.append(record)
            atomic_json(
                output / "status.json",
                {"state": "running", "completed": len(records), "expected": 10},
            )
            print(
                json.dumps(
                    {
                        k: record[k]
                        for k in (
                            "sequence_id",
                            "condition",
                            "response",
                            "correct",
                            "token_counts",
                        )
                    }
                ),
                flush=True,
            )
            del features, prepared
        del inputs, pixels, grid
    summary = {
        "scope": contract["scope"],
        "complete": True,
        "clips": 5,
        "conditions": {
            condition: {
                "correct": sum(
                    r["correct"] for r in records if r["condition"] == condition
                ),
                "total": 5,
                "valid_json": sum(
                    r["valid_json"] for r in records if r["condition"] == condition
                ),
                "visual_tokens": sum(
                    r["token_counts"]["language_visual_tokens_kept"]
                    for r in records
                    if r["condition"] == condition
                ),
            }
            for condition in ("full", "mesh_only_tokens")
        },
        "records": records,
    }
    atomic_json(output / "summary.json", summary)
    atomic_json(
        output / "status.json", {"state": "complete", "completed": 10, "expected": 10}
    )
    print("COMPLETE " + json.dumps(summary["conditions"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--run-name", default="paired_direct_v1")
    parser.add_argument("--max-pixels", type=int, default=200704)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
