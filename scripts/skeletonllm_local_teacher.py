"""Local, label-conditioned SkeletonLLM teacher using the Stage-2 renderer."""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlparse
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_preprocessing/scripts"))
from run_ntu_extensions import (  # noqa: E402
    atomic_json,
    file_hash,
    fingerprint,
    load_suite,
    repair_incomplete_tail,
)


def validate_settings(settings):
    url = urlparse(settings["base_url"])
    if (
        settings["backend"] != "ollama"
        or url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username
        or url.password
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
    ):
        raise ValueError("Local teacher requires a loopback Ollama HTTP endpoint")
    if not settings.get("model") or len(settings.get("digest", "")) != 64:
        raise ValueError("A teacher model and pinned digest are required")
    if settings["think"] is not False:
        raise ValueError(
            "Distill explicit answer content, not a hidden thinking channel"
        )
    for key in (
        "num_ctx",
        "max_tokens",
        "retry_max_tokens",
        "max_attempts",
        "timeout_seconds",
        "preview_samples",
    ):
        if settings[key] <= 0:
            raise ValueError(f"{key} must be positive")
    return settings


def load_choice(root):
    path = root / "teacher_config.json"
    return validate_settings(json.loads(path.read_text())) if path.exists() else None


def configure(root, path):
    settings = validate_settings(yaml.safe_load(path.read_text()))
    existing = load_choice(root)
    if existing == settings:
        return settings
    if existing is not None or any(
        (root / p).exists()
        for p in (
            "annotations/teacher_rationales.jsonl",
            "annotations/crdistill.jsonl",
            "teacher_qwen27b/contract.json",
            "stage3/training_args.json",
        )
    ):
        raise ValueError(
            "Teacher selection is locked; use a separate experiment for a change"
        )
    atomic_json(root / "teacher_config.json", settings)
    atomic_json(
        root / "teacher_selection.json",
        {
            "selected_at": time.time(),
            "config_sha256": fingerprint(settings),
            "source": str(path.resolve()),
            "authorization": "user_requested_local_qwen_teacher",
            "paid_api": False,
            "paper_teacher_reproduced": False,
        },
    )
    return settings


def request_json(settings, endpoint, payload=None):
    request = urllib.request.Request(
        settings["base_url"].rstrip("/") + endpoint,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(
        request, timeout=settings["timeout_seconds"]
    ) as response:
        return json.load(response)


def preflight(settings):
    tags = request_json(settings, "/api/tags")["models"]
    matches = [tag for tag in tags if tag["name"] == settings["model"]]
    if len(matches) != 1 or matches[0]["digest"] != settings["digest"]:
        raise ValueError("Local teacher model is missing or its pinned digest changed")
    info = request_json(settings, "/api/show", {"model": settings["model"]})
    if "vision" not in info.get("capabilities", []):
        raise ValueError("Teacher must support vision")
    return {key: matches[0][key] for key in ("name", "digest", "details")}


def assert_gpu_idle(index):
    uuid = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={index}",
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader",
        ],
        text=True,
    )
    if any(line.split(",", 1)[0].strip() == uuid for line in processes.splitlines()):
        raise RuntimeError(
            f"GPU {index} has a compute process; refusing to compete with training"
        )


def training_records(root, split):
    from skeletonllm.data.ntu_meta import (
        NTU60_CLASSES,
        is_ntu60_cs_train_file,
        parse_sample_id,
        seen_action_ids,
    )

    seen_classes = set(seen_action_ids(split))
    records = {}
    for line in (root / "annotations/mqa.jsonl").read_text().splitlines():
        row = json.loads(line)
        name = row["id"]
        ids = parse_sample_id(name)
        if (
            name in records
            or not ids
            or not is_ntu60_cs_train_file(name)
            or ids["action"] not in seen_classes
            or Path(row["image"]).stem != name
        ):
            raise ValueError(f"Invalid/duplicate/out-of-split teacher sample: {name}")
        label = NTU60_CLASSES[ids["action"] - 1]
        if row["conversations"][-1]["value"] != label:
            raise ValueError(f"Training label mismatch: {name}")
        records[name] = {"id": name, "label": label, "image": row["image"]}
    if not records:
        raise ValueError("No audited training samples")
    return records


def balanced_order(records):
    groups = defaultdict(list)
    for record in sorted(records.values(), key=lambda r: r["id"]):
        groups[record["label"]].append(record)
    return [
        group[i]
        for i in range(max(map(len, groups.values())))
        for _, group in sorted(groups.items())
        if i < len(group)
    ]


def validate_rationale(text, label, finish_reason="stop"):
    if finish_reason != "stop":
        raise ValueError("Teacher output was truncated or did not finish normally")
    lines = text.strip().splitlines()
    if not lines or lines[-1].strip().casefold() != f"Label: {label}".casefold():
        raise ValueError(
            "Teacher output must end with the exact ground-truth Label line"
        )
    if sum(line.strip().lower().startswith("label:") for line in lines) != 1:
        raise ValueError("Teacher output has multiple Label lines")
    body = "\n".join(lines[:-1]).strip()
    if len(body) < 40 or len(body.split()) < 8:
        raise ValueError("Teacher output lacks an action explanation")
    if "<think>" in text.lower() or "</think>" in text.lower():
        raise ValueError("Hidden-thinking markup is not a distillation target")
    return text.strip()


def resume_records(path, expected, contract_id):
    if not path.exists():
        return {}
    data = path.read_bytes()
    lines = data.splitlines() if data.endswith(b"\n") else data.split(b"\n")[:-1]
    records = {}
    for line in lines:
        record = json.loads(line)
        name = record["id"]
        if name not in expected or name in records:
            raise ValueError(f"Unknown or duplicate teacher sample: {name}")
        if (
            record["contract_id"] != contract_id
            or record["label"] != expected[name]["label"]
        ):
            raise ValueError("Teacher record provenance mismatch")
        validate_rationale(record["rationale"], record["label"])
        records[name] = record
    repair_incomplete_tail(path)
    return records


def frame_paths(root, name):
    paths = [
        root / "teacher_frames" / name / f"frame_{i:02d}.png" for i in range(1, 13)
    ]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError(f"Incomplete Stage-2 rendered frames: {name}")
    return paths


def prepare_frames(root, records, contract_id):
    import torch
    from PIL import Image
    from visualize.draction_visualize import render_file

    weights = root / "stage2_draction.safetensors"
    ordered = balanced_order(records)
    for index, row in enumerate(ordered, 1):
        folder = root / "teacher_frames" / row["id"]
        marker = folder / "teacher_render.json"
        if marker.exists():
            meta = json.loads(marker.read_text())
            if meta["contract_id"] != contract_id:
                raise ValueError("Rendered teacher frame contract changed")
            paths = frame_paths(root, row["id"])
            if meta["frame_sha256"] != [file_hash(p) for p in paths]:
                raise ValueError("Cached teacher frame checksum mismatch")
            continue
        frames, indices, loaded = render_file(
            input_path=root / "valid_skeletons" / row["image"],
            weight_path=weights,
            skeleton_type="ntu",
            render_frames=12,
            render_size=448,
            num_line_samples=10,
            fov_degrees=60.0,
            enable_nfm=True,
            sample_seed=0,
            device=torch.device("cuda:0"),
        )
        if not loaded["exact_topology"] or not torch.isfinite(frames).all():
            raise ValueError(f"Invalid trained renderer output: {row['id']}")
        folder.mkdir(parents=True, exist_ok=True)
        array = frames.detach().clamp(0, 1).mul(255).round().byte().cpu().numpy()
        if array.shape != (12, 448, 448, 3):
            raise ValueError(f"Unexpected rendered frame shape: {array.shape}")
        for i, frame in enumerate(array, 1):
            Image.fromarray(frame).save(folder / f"frame_{i:02d}.png")
        atomic_json(
            marker,
            {
                "contract_id": contract_id,
                "frame_indices": indices,
                "load_report": loaded,
                "frame_sha256": [file_hash(p) for p in frame_paths(root, row["id"])],
            },
        )
        atomic_json(
            root / "teacher_qwen27b/status.json",
            {
                "state": "rendering",
                "completed": index,
                "expected": len(ordered),
            },
        )
        if index % 100 == 0:
            print(f"Rendered {index}/{len(ordered)} training clips", flush=True)


def teacher_payload(settings, label, paths, attempt):
    from skeletonllm.data.prompts import SYSTEM_PROMPT, build_cr_teacher_prompt

    # Ollama attaches an ordered image list; retain the upstream instruction verbatim.
    prompt = "".join(f"Frame{i}:\n" for i in range(1, len(paths) + 1))
    prompt += build_cr_teacher_prompt(label, num_frames=0)
    return {
        "model": settings["model"],
        "stream": False,
        "think": False,
        "keep_alive": "15m",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": prompt,
                "images": [
                    base64.b64encode(p.read_bytes()).decode("ascii") for p in paths
                ],
            },
        ],
        "options": {
            "temperature": settings["temperature"],
            "seed": settings["seed"] + attempt,
            "num_ctx": settings["num_ctx"],
            "num_predict": settings["max_tokens"]
            if attempt == 0
            else settings["retry_max_tokens"],
        },
    }


def generate(root, settings, records, contract_id):
    output = root / "teacher_qwen27b"
    path = root / "annotations/teacher_rationales.jsonl"
    done = resume_records(path, records, contract_id)
    ordered = balanced_order(records)
    preview_ids = [r["id"] for r in ordered[: settings["preview_samples"]]]
    failures = []
    with path.open("a") as handle:
        for row in ordered:
            name = row["id"]
            if name in done:
                continue
            paths = frame_paths(root, name)
            hashes = [file_hash(p) for p in paths]
            marker = json.loads((paths[0].parent / "teacher_render.json").read_text())
            if marker["contract_id"] != contract_id or marker["frame_sha256"] != hashes:
                raise ValueError(f"Teacher frame provenance mismatch: {name}")
            for attempt in range(settings["max_attempts"]):
                started = time.monotonic()
                response = {}
                text = ""
                try:
                    payload = teacher_payload(settings, row["label"], paths, attempt)
                    response = request_json(settings, "/api/chat", payload)
                    text = response.get("message", {}).get("content", "")
                    rationale = validate_rationale(
                        text, row["label"], response.get("done_reason")
                    )
                    record = {
                        "id": name,
                        "label": row["label"],
                        "rationale": rationale,
                        "contract_id": contract_id,
                        "teacher_model": settings["model"],
                        "teacher_digest": settings["digest"],
                        "frame_sha256": hashes,
                        "prompt": payload["messages"][-1]["content"],
                        "options": payload["options"],
                        "think": False,
                        "attempt": attempt + 1,
                        "elapsed_seconds": time.monotonic() - started,
                        "usage": {
                            key: response.get(key)
                            for key in (
                                "prompt_eval_count",
                                "eval_count",
                                "total_duration",
                                "eval_duration",
                            )
                        },
                    }
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    done[name] = record
                    break
                except (ValueError, RuntimeError, OSError) as exc:
                    with (output / "errors.jsonl").open("a") as errors:
                        errors.write(
                            json.dumps(
                                {
                                    "id": name,
                                    "attempt": attempt + 1,
                                    "error": str(exc),
                                    "content": text,
                                    "finish_reason": response.get("done_reason"),
                                }
                            )
                            + "\n"
                        )
                    time.sleep(min(2**attempt, 10))
            else:
                failures.append(name)
            atomic_json(
                output / "status.json",
                {
                    "state": "generating",
                    "completed": len(done),
                    "expected": len(records),
                    "failed_this_run": len(failures),
                    "teacher": settings["model"],
                },
            )
            if (
                all(name in done for name in preview_ids)
                and not (output / "preview.json").exists()
            ):
                atomic_json(
                    output / "preview.json",
                    {
                        "note": "Format checked only; visual grounding has not been manually reviewed.",
                        "records": [done[name] for name in preview_ids],
                    },
                )
            print(
                f"Teacher {len(done)}/{len(records)}, failed {len(failures)}",
                flush=True,
            )
            if len(failures) >= 10:
                raise RuntimeError(
                    "Ten samples exhausted retries; stopping for inspection"
                )
    if set(done) != set(records):
        raise ValueError(
            f"Incomplete teacher data: {len(done)}/{len(records)}; resume to retry failures"
        )
    atomic_json(
        output / "COMPLETED.json",
        {
            "contract_id": contract_id,
            "count": len(done),
            "rationales_sha256": file_hash(path),
            "teacher": settings["model"],
            "paper_teacher_reproduced": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/eval/ntu_rgbd_extensions.yaml"
    )
    parser.add_argument(
        "--stage", choices=["preflight", "render", "generate"], required=True
    )
    args = parser.parse_args()
    config = load_suite(args.config)
    root = Path(config["output_root"]) / "skeletonllm"
    settings = load_choice(root)
    if settings is None:
        raise ValueError("Select a local teacher with --stage configure-teacher first")
    identity = preflight(settings)
    if args.stage == "preflight":
        print(
            json.dumps(
                {"teacher": identity, "inference_started": False, "paid_api": False},
                indent=2,
            )
        )
        return
    if not (root / "stage2/COMPLETED.json").exists():
        raise ValueError("Teacher input requires a completed Stage 2 checkpoint")
    repo = root / "upstream"
    sys.path.insert(0, str(repo))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["physical_gpu"])
    records = training_records(root, config["skeletonllm"]["split"])
    output = root / "teacher_qwen27b"
    output.mkdir(exist_ok=True)
    contract = {
        "version": 1,
        "settings": settings,
        "identity": identity,
        "annotation_sha256": file_hash(root / "annotations/mqa.jsonl"),
        "renderer_sha256": file_hash(root / "stage2_draction.safetensors"),
        "upstream_prompt_sha256": file_hash(repo / "skeletonllm/data/prompts.py"),
        "renderer_code_sha256": file_hash(repo / "visualize/draction_visualize.py"),
        "generator_sha256": file_hash(Path(__file__)),
        "render": {"frames": 12, "size": 448, "seed": 0, "temporal_gru": True},
        "label_conditioned": True,
        "split": config["skeletonllm"]["split"],
        "expected": len(records),
        "paper_teacher_reproduced": False,
    }
    with (output / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract_path = output / "contract.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("Teacher contract changed; refusing to mix generated data")
        atomic_json(contract_path, contract)
        assert_gpu_idle(config["physical_gpu"])
        contract_id = fingerprint(contract)
        if args.stage == "render":
            prepare_frames(root, records, contract_id)
        else:
            try:
                generate(root, settings, records, contract_id)
            finally:
                request_json(
                    settings,
                    "/api/generate",
                    {"model": settings["model"], "keep_alive": 0},
                )


if __name__ == "__main__":
    main()
