"""Hash-selected screening and disjoint confirmation for background attention sinks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
    validate_manifest,
)
from motion_understanding.inference.qwen_mesh_token_conditions import (
    prepare_condition,
)
from motion_understanding.inference.qwen_mesh_token_drop import (
    build_selected_language_input,
    greedy_from_embeds,
    selected_vision_features,
)
from motion_understanding.inference.qwen_mesh_attention_sink import (
    PROTOCOL,
    LanguageSinkProbe,
    VisionSinkProbe,
    anchor_vision_features,
    mass_attention,
    selection_with_anchors,
)
from motion_understanding.utils.mesh_experiment import (
    atomic_json,
    file_hash,
    immutable_json,
)
from evaluate_ntu_mesh_token_conditions import process_images
from evaluate_ntu_mesh_token_drop_full import original_test_images
from run_ntu_mesh_token_drop import check_model, parse_response
from run_ntu_mesh_tome import idle, load_checkpoint
from summarize_ntu_token_drop_full import exact_label_field


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def screen_inventory(clips, config):
    screen, diagnostic = [], []
    for action in sorted({c["action_id"] for c in clips}):
        ranked = sorted(
            (c for c in clips if c["action_id"] == action),
            key=lambda c: hashlib.sha256(
                f"{config['screen_seed']}:{c['sequence_id']}".encode()
            ).hexdigest(),
        )
        screen.extend(c["sequence_id"] for c in ranked[: config["screen_per_action"]])
        diagnostic.extend(
            c["sequence_id"] for c in ranked[: config["diagnostic_per_action"]]
        )
    return {
        "screen": sorted(screen),
        "diagnostic": sorted(diagnostic),
        "confirmation": [
            c["sequence_id"] for c in clips if c["sequence_id"] not in screen
        ],
        "rule": "within-action SHA256 ranking, independent of responses/correctness",
    }


def code_contract():
    paths = [
        Path(__file__),
        Path("scripts/evaluate_ntu_mesh_token_conditions.py"),
        Path("scripts/evaluate_ntu_mesh_token_drop_full.py"),
        Path("scripts/run_ntu_mesh_token_drop.py"),
        Path("scripts/run_ntu_mesh_tome.py"),
        Path("scripts/summarize_ntu_token_drop_full.py"),
    ]
    paths += [
        Path("src/motion_understanding/inference") / f"{name}.py"
        for name in (
            "qwen_mesh_attention_sink",
            "qwen_mesh_token_drop",
            "qwen_mesh_token_conditions",
            "ntu_mesh_token_drop_evaluation",
        )
    ]
    return {str(p): file_hash(p) for p in paths}


@torch.inference_mode()
def run(args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    config = read(args.config)
    root, source_root = Path(config["output_root"]), Path(config["source_root"])
    root.mkdir(parents=True, exist_ok=True)
    source = read(source_root / "source_contract.json")
    if file_hash(Path(source["source_manifest"])) != source["source_manifest_sha256"]:
        raise ValueError("Historical source manifest changed")
    clips = validate_manifest(read(source["source_manifest"]))
    inventory = screen_inventory(clips, config)
    immutable_json(root / "split.json", inventory)
    conditions = (
        config["screen_conditions"]
        if args.phase == "screen"
        else read(root / "selection.json")["conditions"]
    )
    wanted = set(
        inventory["screen"] if args.phase == "screen" else inventory["confirmation"]
    )
    selected = [c for c in clips if c["sequence_id"] in wanted]
    selected = [
        c for i, c in enumerate(selected) if i % config["workers"] == args.worker
    ]
    output = root / f"{args.phase}_worker_{args.worker}"
    output.mkdir(exist_ok=True)
    lock = (output / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not idle([args.gpu]):
        raise RuntimeError("Selected GPU is occupied; preserve other jobs")
    baseline_path = Path(config["baseline_predictions"])
    baseline = {
        (r["sequence_id"], r["condition"]): r
        for r in map(json.loads, baseline_path.read_text().splitlines())
    }
    pilot = read(Path(config["pilot_root"]) / "paired_direct_v2/contract.json")
    contract = {
        "config": config,
        "config_sha256": file_hash(args.config),
        "protocol": PROTOCOL,
        "code_sha256": code_contract(),
        "phase": args.phase,
        "conditions": conditions,
        "worker": args.worker,
        "gpu": args.gpu,
        "clips": [c["sequence_id"] for c in selected],
        "source_manifest_sha256": source["source_manifest_sha256"],
        "inventory_sha256": source["inventory_sha256"],
        "baseline_predictions_sha256": file_hash(baseline_path),
        "prompt_sha256": hashlib.sha256(
            source["direct_contract"]["prompt"].encode()
        ).hexdigest(),
        "model": {**pilot["model"], "device_map": {"": args.gpu}},
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "hardware": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,driver_version,power.limit",
                "--format=csv",
            ],
            text=True,
        ),
    }
    immutable_json(output / "contract.json", contract)
    snapshot = output / "source_snapshot"
    for filename, digest in contract["code_sha256"].items():
        dest = snapshot / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and file_hash(dest) != digest:
            raise ValueError("Execution snapshot changed")
        if not dest.exists():
            dest.write_bytes(Path(filename).read_bytes())
    records = output / "records"
    records.mkdir(exist_ok=True)
    status = {
        "state": "loading",
        "total_clips": len(selected),
        "conditions": conditions,
        "updated_at": now(),
    }
    atomic_json(output / "status.json", status)
    check_model(Path(config["model_path"]), source["hf_model_manifest"])
    inventory_file = source_root / "source_reference/frame_inventory.json"
    if file_hash(inventory_file) != source["inventory_sha256"]:
        raise ValueError("Frame checksum inventory changed")
    frame_inventory = {r["path"]: r["sha256"] for r in read(inventory_file)}
    torch.set_num_threads(4)
    torch.cuda.set_device(args.gpu)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(
        config["model_path"], local_files_only=True
    )
    if not (
        np.array_equal(processor.image_processor.image_mean, [0.5] * 3)
        and np.array_equal(processor.image_processor.image_std, [0.5] * 3)
    ):
        raise ValueError("Processor normalization changed")
    model, loading = load_checkpoint(
        Qwen3_5ForConditionalGeneration, config["model_path"], {"": args.gpu}
    )
    atomic_json(output / "loading.json", loading)
    vision = model.model.visual
    prompt, labels = source["direct_contract"]["prompt"], source["action_labels"]
    first = True
    started = time.monotonic()
    for index, clip in enumerate(selected):
        seq = clip["sequence_id"]
        if all((records / f"{seq}__{c}.json").exists() for c in conditions):
            continue
        images, hashes = original_test_images(source_root, clip)
        if any(
            frame_inventory[
                str(Path(path).relative_to(source_root / "source_artifacts"))
            ]
            != digest
            for path, digest in hashes.items()
        ):
            raise ValueError("Original frame hash changed")
        inputs = process_images(processor, model, images, prompt)
        pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
        dense = prepare_condition(vision, pixels, grid, "full")
        is_diagnostic = args.phase == "screen" and seq in inventory["diagnostic"]
        layers = (0, 8, 17, 26) if is_diagnostic else (0,)
        # Native full vision is also the shared stage-control computation; its
        # features are never reused for early-drop conditions.
        with VisionSinkProbe(vision, dense, layers) as probe:
            native = torch.cat(
                model.get_image_features(pixels, grid, return_dict=True).pooler_output
            )
        scores = probe.scores[0]
        if first:
            selected_native = selected_vision_features(vision, pixels, grid, dense)
            torch.testing.assert_close(selected_native, native, rtol=0, atol=0)
            prepared, position, _ = build_selected_language_input(
                model, inputs, native, dense
            )
            a = model(**inputs, use_cache=False, logits_to_keep=1).logits
            b = model(**prepared, use_cache=False, logits_to_keep=1).logits
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            ids, _ = greedy_from_embeds(model, prepared, position)
            native_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=192,
                use_cache=True,
                logits_to_keep=1,
            )[0, inputs["input_ids"].shape[1] :].tolist()
            response = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            if ids != native_ids or response != baseline[seq, "full"]["response"]:
                raise ValueError(
                    "Native/all-keep/EOS/historical response parity failed"
                )
            hidden = vision.blocks[0].norm1(
                vision.patch_embed(pixels) + vision.fast_pos_embed_interpolate(grid)
            )
            angles = torch.cat((vision.rot_pos_emb(grid),) * 2, -1)
            positions = (angles.cos(), angles.sin())
            boundaries = torch.nn.functional.pad(
                torch.tensor(
                    dense.raw_lengths, device=pixels.device, dtype=torch.int32
                ).cumsum(0, dtype=torch.int32),
                (1, 0),
            )
            custom = mass_attention(
                vision.blocks[0].attn,
                hidden,
                positions,
                dense.raw_lengths,
                torch.ones(len(hidden), device=pixels.device),
            )
            expected = vision.blocks[0].attn(
                hidden, cu_seqlens=boundaries, position_embeddings=positions
            )
            torch.testing.assert_close(custom, expected, rtol=0, atol=0)
            atomic_json(
                output / "parity.json",
                {
                    "native_features_exact": True,
                    "native_logits_exact": True,
                    "native_eos_ids_exact": True,
                    "historical_full_response_exact": True,
                    "unit_mass_custom_attention_exact": True,
                    "sequence_id": seq,
                },
            )
            del a, b, hidden, selected_native, custom, expected
            first = False
        diagnostics = {"sequence_id": seq, "vision": probe.rows, "language": {}}
        for condition in conditions:
            target = records / f"{seq}__{condition}.json"
            if target.exists():
                continue
            begin = time.monotonic()
            if condition == "full":
                plan, features, anchors = dense, native, []
            else:
                method = "late_mesh" if condition == "mesh_only_tokens" else condition
                plan, sizes, anchors = selection_with_anchors(
                    dense, method, scores, sequence_id=seq
                )
                features = (
                    native[plan.merged_keep]
                    if condition.startswith("late_")
                    else anchor_vision_features(vision, pixels, grid, plan, sizes)
                )
            prepared, next_position, keep = build_selected_language_input(
                model, inputs, features, plan
            )
            if is_diagnostic and condition in (
                "full",
                "mesh_only_tokens",
                "sink4",
                "late_mesh",
            ):
                with LanguageSinkProbe(
                    model,
                    inputs["input_ids"][:, keep],
                    dense.group_mesh[plan.merged_keep],
                ) as lm_probe:
                    diagnostic_output = model(
                        **prepared, use_cache=False, logits_to_keep=1
                    )
                diagnostics["language"][condition] = lm_probe.rows
                del diagnostic_output
            ids, _ = greedy_from_embeds(
                model, prepared, next_position, max_new_tokens=192
            )
            response = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            parsed = parse_response(response, labels)
            exact = exact_label_field(response, labels)
            eos = model.generation_config.eos_token_id
            eos = {eos} if isinstance(eos, int) else set(eos)
            row = {
                "sequence_id": seq,
                "action": clip["action"],
                "action_id": clip["action_id"],
                "condition": condition,
                "response": response,
                **parsed,
                "correct": parsed["parsed_label"] == clip["action"],
                "exact_label": exact,
                "exact_correct": exact == clip["action"],
                "generated_ids": ids,
                "ended_with_eos": ids[-1] in eos,
                "token_counts": plan.counts(),
                "anchors": anchors,
                "source_frame_indices": clip["frame_indices"],
                "source_hashes": hashes,
                "image_grid_thw": grid.tolist(),
                "seconds": time.monotonic() - begin,
                "timing_scope": "diagnostic elapsed; shared dense/score work excluded, not a performance benchmark",
                "created_at": now(),
            }
            if condition in ("full", "mesh_only_tokens"):
                row["historical_response_exact"] = (
                    response == baseline[seq, condition]["response"]
                )
                if not row["historical_response_exact"]:
                    raise ValueError(
                        f"Fresh historical control response differs: {seq} {condition}"
                    )
            atomic_json(target, row)
            del prepared, features
        if is_diagnostic:
            diagdir = output / "diagnostics"
            diagdir.mkdir(exist_ok=True)
            atomic_json(diagdir / f"{seq}.json", diagnostics)
            torch.save(
                {
                    "grid": grid.cpu(),
                    "group_mesh": dense.group_mesh.cpu(),
                    "scores": {k: v.cpu() for k, v in probe.scores.items()},
                },
                diagdir / f"{seq}.pt",
            )
        status.update(
            state="running",
            completed_clips=index + 1,
            total_predictions=len(list(records.glob("*.json"))),
            elapsed_seconds=time.monotonic() - started,
            last_sequence=seq,
            updated_at=now(),
        )
        atomic_json(output / "status.json", status)
        print(json.dumps(status), flush=True)
        del native, inputs, pixels, grid, probe, scores
        gc.collect()
    status.update(
        state="complete",
        completed_clips=len(selected),
        total_predictions=len(list(records.glob("*.json"))),
        updated_at=now(),
    )
    atomic_json(output / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=("screen", "confirm"), required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    run(parser.parse_args())
