"""Activate a local teacher, or build Stage-3 data after Stage 2 completes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from skeletonllm_local_teacher import (
    ROOT,
    assert_gpu_idle,
    atomic_json,
    configure,
    file_hash,
    fingerprint,
    load_choice,
    load_suite,
    preflight,
    request_json,
    training_records,
    validate_settings,
)


def pipeline(config, config_path):
    root = Path(config["output_root"]) / "skeletonllm"
    settings = load_choice(root)
    if settings is None:
        raise ValueError("Local teacher has not been configured")
    if not (root / "stage2/COMPLETED.json").exists():
        raise ValueError("Teacher input requires a completed Stage 2 checkpoint")
    preflight(settings)
    assert_gpu_idle(config["physical_gpu"])
    repo = root / "upstream"
    sys.path.insert(0, str(repo))
    records = training_records(root, config["skeletonllm"]["split"])
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(config["physical_gpu"]),
        "PYTHONPATH": str(repo),
        "TOKENIZERS_PARALLELISM": "false",
    }
    python = config["skeletonllm"]["python"]

    def run(*args):
        subprocess.run([python, *map(str, args)], cwd=repo, env=env, check=True)

    atomic_json(
        root / "teacher_authorization.json",
        {
            "authorized": True,
            "teacher_model": settings["model"],
            "backend": "ollama",
            "paid_api": False,
            "api_key_source": None,
            "paper_teacher_reproduced": False,
        },
    )
    atomic_json(
        root / "status.json",
        {
            "state": "running",
            "stage": "teacher_rationales",
            "teacher": settings["model"],
        },
    )
    weights = root / "stage2_draction.safetensors"
    if not weights.exists():
        temporary = weights.with_suffix(".part.safetensors")
        run(
            repo / "tools/export_draction_weights.py",
            "--checkpoint",
            root / "stage2",
            "--output",
            temporary,
            "--name",
            "ntu60_stage2_full_gru",
        )
        temporary.replace(weights)
    for stage in ("render", "generate"):
        run(
            ROOT / "scripts/skeletonllm_local_teacher.py",
            "--config",
            config_path.resolve(),
            "--stage",
            stage,
        )
    loaded = request_json(settings, "/api/ps").get("models", [])
    if any(m.get("name") == settings["model"] for m in loaded):
        raise RuntimeError("Teacher model is still loaded; refusing to start Stage 3")
    annotation = root / "annotations/crdistill.jsonl"
    run(
        repo / "tools/build_crdistill_annotation.py",
        "--rationales",
        root / "annotations/teacher_rationales.jsonl",
        "--skeleton-root",
        root / "valid_skeletons",
        "--output",
        annotation,
    )
    generated = [json.loads(line) for line in annotation.read_text().splitlines()]
    if len(generated) != len(records) or {r["id"] for r in generated} != set(records):
        raise ValueError(
            "Stage-3 annotation has missing, duplicate or out-of-split samples"
        )
    marker = root / "teacher_qwen27b/COMPLETED.json"
    completed = json.loads(marker.read_text())
    completed.update(
        annotation_sha256=file_hash(annotation), settings_sha256=fingerprint(settings)
    )
    atomic_json(marker, completed)
    atomic_json(
        root / "status.json",
        {
            "state": "prepared",
            "stage": "teacher_rationales",
            "teacher": settings["model"],
            "completed": len(generated),
            "expected": len(records),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/eval/ntu_rgbd_extensions.yaml"
    )
    parser.add_argument("--stage", choices=["configure", "pipeline"], required=True)
    parser.add_argument("--teacher-config", type=Path)
    args = parser.parse_args()
    config = load_suite(args.config)
    root = Path(config["output_root"]) / "skeletonllm"
    if args.stage == "configure":
        if args.teacher_config is None:
            parser.error("--teacher-config is required")
        settings = validate_settings(yaml.safe_load(args.teacher_config.read_text()))
        identity = preflight(settings)
        configure(root, args.teacher_config)
        print(
            json.dumps(
                {"configured": settings, "model": identity, "inference_started": False},
                indent=2,
            )
        )
        return
    try:
        pipeline(config, args.config)
    except Exception as exc:
        atomic_json(
            root / "status.json",
            {
                "state": "blocked",
                "stage": "teacher_rationales",
                "error": str(exc),
            },
        )
        raise


if __name__ == "__main__":
    main()
