"""Prepare, train and evaluate the four official SkeletonLLM stages separately."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_preprocessing/scripts"))
from run_ntu_extensions import atomic_json, load_suite  # noqa: E402
from run_ntu_rgbd_demo import _load_json, _write_json  # noqa: E402
from preprocessing.datasets.ntu_rgbd import load_official_missing_skeleton_ids  # noqa: E402
from skeletonllm_local_teacher import load_choice  # noqa: E402


def run_command(command, *, cwd, log, env):
    print("Running:", " ".join(str(p) for p in command), flush=True)
    with log.open("a") as handle:
        subprocess.run(
            [str(p) for p in command],
            cwd=cwd,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )


def setup(config):
    spec = config["skeletonllm"]
    root = Path(config["output_root"]) / "skeletonllm"
    root.mkdir(parents=True, exist_ok=True)
    repo = root / "upstream"
    if not repo.exists():
        subprocess.run(
            [
                "git",
                "-C",
                spec["repo"],
                "worktree",
                "add",
                "--detach",
                str(repo),
                spec["commit"],
            ],
            check=True,
        )
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != spec["commit"]:
        raise ValueError("SkeletonLLM upstream revision mismatch")
    patch = ROOT / "scripts/skeletonllm_paper_gru.patch"
    apply_command = ["git", "-C", str(repo), "apply", "--unidiff-zero"]
    reverse = subprocess.run(
        [*apply_command, "--reverse", "--check", str(patch)],
        capture_output=True,
    )
    if reverse.returncode:
        subprocess.run([*apply_command, "--check", str(patch)], check=True)
        subprocess.run([*apply_command, str(patch)], check=True)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(config["physical_gpu"]),
        "LAUNCHER": "pytorch",
        "PYTHONPATH": str(repo),
        "TOKENIZERS_PARALLELISM": "false",
        "PATH": str(Path(spec["python"]).parent) + os.pathsep + os.environ["PATH"],
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    _write_json(
        root / "provenance.json",
        {
            "upstream_commit": revision,
            "paper_variant": "four_stages_with_temporal_gru",
            "patch": patch.read_text(),
            "config": spec,
            "local_teacher": load_choice(root),
            "execution": {"save_strategy": "steps", "save_steps": 500,
                          "save_total_limit": 2, "explicit_distributed_cleanup": True},
            "gpu": config["physical_gpu"],
        },
    )
    return spec, root, repo, env


def prepare(config, spec, root, repo, env):
    data = root / "valid_skeletons"
    data.mkdir(exist_ok=True)
    missing = load_official_missing_skeleton_ids()
    excluded = []
    for path in sorted(Path(spec["skeleton_root"]).glob("*.skeleton")):
        if path.stem in missing:
            excluded.append(path.stem)
            continue
        target = data / path.name
        if not target.exists():
            target.symlink_to(path)
    ann = root / "annotations"
    ann.mkdir(exist_ok=True)
    for name, tool in [
        ("mqa", "build_ntu_annotation.py"),
        ("discft", "build_discft_annotation.py"),
    ]:
        path = ann / f"{name}.jsonl"
        if not path.exists():
            run_command(
                [
                    spec["python"],
                    repo / "tools" / tool,
                    "--skeleton-root",
                    data,
                    "--output",
                    path,
                    "--split",
                    spec["split"],
                ],
                cwd=repo,
                log=root / "prepare.log",
                env=env,
            )
    sys.path.insert(0, str(repo))
    from skeletonllm.data.ntu_meta import (
        is_ntu60_cs_train_file,
        parse_sample_id,
        seen_action_ids,
    )

    seen = set(seen_action_ids(spec["split"]))
    counts = {}
    for name in ("mqa", "discft"):
        records = [
            json.loads(line)
            for line in (ann / f"{name}.jsonl").read_text().splitlines()
        ]
        for record in records:
            sample_id = Path(record["image"]).stem
            if (
                not is_ntu60_cs_train_file(sample_id)
                or parse_sample_id(sample_id)["action"] not in seen
            ):
                raise ValueError(f"Training split leakage: {sample_id}")
        counts[name] = len(records)
    test_manifest = _load_json(Path(config["source_root"]) / "manifest.json")
    test_root = root / "test_skeletons"
    test_root.mkdir(exist_ok=True)
    for clip in test_manifest["clips"]:
        path = test_root / f"{clip['sequence_id']}.skeleton"
        if not path.exists():
            path.symlink_to(clip["skeleton_path"])
    _write_json(
        root / "data_audit.json",
        {
            "annotation_counts": counts,
            "seen_classes": sorted(seen),
            "test_samples": len(test_manifest["clips"]),
            "official_exclusions": excluded,
            "disjoint_subjects_and_classes": True,
        },
    )
    _write_json(
        root / "status.json",
        {"state": "prepared", "stage": "data", "annotation_counts": counts},
    )


def training_args(spec, root, repo, stage: int, smoke: bool):
    for key, expected in [
        ("batch_size", 2),
        ("per_device_batch_size", 1),
        ("render_frames", 12),
        ("render_size", 448),
    ]:
        if spec[key] != expected:
            raise ValueError(f"Paper protocol requires {key}={expected}")
    inputs = {
        1: Path(spec["model_path"]),
        2: root / "stage1",
        3: root / "stage2",
        4: root / "stage3_merged",
    }
    annotations = {1: "mqa", 2: "discft", 3: "crdistill", 4: "mqa"}
    output = root / (f"smoke_stage{stage}" if smoke else f"stage{stage}")
    output.mkdir(exist_ok=True)
    annotation = root / "annotations" / f"{annotations[stage]}.jsonl"
    if not annotation.exists():
        raise FileNotFoundError(f"Stage {stage} requires {annotation}")
    if not (inputs[stage] / "config.json").is_file():
        raise FileNotFoundError(f"Starting checkpoint missing: {inputs[stage]}")
    if (inputs[stage] / "model.safetensors.index.json").is_file():
        weight_files = set(
            _load_json(inputs[stage] / "model.safetensors.index.json")[
                "weight_map"
            ].values()
        )
        if not all((inputs[stage] / name).is_file() for name in weight_files):
            raise FileNotFoundError("Starting model download is incomplete")
    meta = {
        "ntu60_finetune": {
            "root": str(root / "valid_skeletons"),
            "annotation": str(annotation),
            "data_augment": False,
            "max_dynamic_patch": 1,
            "repeat_time": 1,
            "length": 0,
        }
    }
    _write_json(output / "meta_config.json", meta)
    values = {
        "model_name_or_path": str(inputs[stage]),
        "conv_style": "internvl2_5",
        "use_fast_tokenizer": False,
        "output_dir": str(output),
        "meta_path": str(output / "meta_config.json"),
        "overwrite_output_dir": True,
        "force_image_size": 448,
        "max_dynamic_patch": 1,
        "down_sample_ratio": 0.5,
        "drop_path_rate": 0.0,
        "use_skeleton": True,
        "skeleton_renderer_trainable": stage != 4,
        "skeleton_enable_nfm": True,
        "skeleton_num_line_samples": 10,
        "skeleton_target_num_frames": 12,
        "skeleton_fovx_deg": 60.0,
        "skeleton_fovy_deg": 60.0,
        "freeze_llm": True,
        "freeze_backbone": True,
        "freeze_mlp": False,
        "use_llm_lora": 32 if stage in (3, 4) else 0,
        "vision_select_layer": -1,
        "dataloader_num_workers": 4,
        "bf16": True,
        "num_train_epochs": spec["epochs"][stage - 1],
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "evaluation_strategy": "no",
        "save_strategy": "no" if smoke else "steps",
        "save_steps": 500,
        "save_total_limit": 2,
        "learning_rate": 2e-5,
        "weight_decay": 0.05,
        "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine",
        "logging_steps": 1,
        "max_seq_length": 16384,
        "do_train": True,
        "grad_checkpoint": True,
        "group_by_length": True,
        "dynamic_image_size": False,
        "use_thumbnail": True,
        "ps_version": "v2",
        "deepspeed": str(repo / "zero_stage1_config.json"),
        "report_to": "tensorboard",
        "seed": 42,
    }
    if smoke:
        values["max_steps"] = 1
    else:
        checkpoints = sorted(
            output.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])
        )
        if checkpoints:
            values["resume_from_checkpoint"] = str(checkpoints[-1])
    path = output / "training_args.json"
    _write_json(path, values)
    return output, path


def train(spec, root, repo, env, stage, smoke):
    output = root / (f"smoke_stage{stage}" if smoke else f"stage{stage}")
    if (output / "COMPLETED.json").exists():
        print(f"Already complete: {output}")
        return
    if stage == 3 and load_choice(root):
        from run_ntu_extensions import file_hash, fingerprint

        completed = _load_json(root / "teacher_qwen27b/COMPLETED.json")
        if (completed.get("annotation_sha256") != file_hash(root / "annotations/crdistill.jsonl")
                or completed.get("settings_sha256") != fingerprint(load_choice(root))
                or completed.get("rationales_sha256") != file_hash(root / "annotations/teacher_rationales.jsonl")):
            raise ValueError("Stage 3 requires the complete, validated local-teacher annotation")
    output, args = training_args(spec, root, repo, stage, smoke)
    atomic_json(
        root / "status.json",
        {"state": "running", "stage": f"{'smoke_' if smoke else ''}stage{stage}"},
    )
    command = [
        spec["python"],
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=1",
        "--master_port=32111",
        ROOT / "scripts/skeletonllm_train_entrypoint.py",
        repo / "skeletonllm/train/skeletonllm_chat_finetune.py",
        args,
    ]
    run_command(command, cwd=repo, log=output / "training.log", env=env)
    log_text = (output / "training.log").read_text(errors="replace")
    if "NaN detected in nfm" in log_text or "'loss': nan" in log_text:
        raise RuntimeError(
            "Training produced non-finite NFM/loss values; checkpoint rejected"
        )
    if not smoke and stage in (3, 4):
        run_command(
            [
                spec["python"],
                repo / "tools/merge_lora.py",
                output,
                root / f"stage{stage}_merged",
            ],
            cwd=repo,
            log=output / "merge.log",
            env=env,
        )
    _write_json(output / "COMPLETED.json", {"stage": stage, "smoke_only": smoke})
    _write_json(
        root / "status.json",
        {
            "state": "smoke_passed" if smoke else "stage_complete",
            "stage": f"stage{stage}",
        },
    )


def teacher(spec, root, repo, env):
    if not (spec.get("allow_paid_teacher") or os.environ.get("SKELETONLLM_ALLOW_PAID_TEACHER") == "1"):
        raise PermissionError(
            "Full paper Stage 3 requires GPT-4o teacher calls; paid generation has not been approved"
        )
    if not os.environ.get(spec["teacher_api_key_env"]):
        raise RuntimeError(
            f"Set {spec['teacher_api_key_env']} securely in the environment"
        )
    atomic_json(root / "teacher_authorization.json", {"authorized": True, "teacher_model": spec["teacher_model"],
                                                      "api_key_source": spec["teacher_api_key_env"]})
    annotation = root / "annotations/mqa.jsonl"
    seen_train = root / "teacher_skeletons"
    seen_train.mkdir(exist_ok=True)
    for line in annotation.read_text().splitlines():
        record = json.loads(line)
        target = seen_train / Path(record["image"]).name
        if not target.exists():
            target.symlink_to(root / "valid_skeletons" / target.name)
    weights = root / "stage2_draction.safetensors"
    frames = root / "teacher_frames"
    rationales = root / "annotations/teacher_rationales.jsonl"
    log = root / "teacher.log"
    if not weights.exists():
        run_command(
            [
                spec["python"],
                repo / "tools/export_draction_weights.py",
                "--checkpoint",
                root / "stage2",
                "--output",
                weights,
                "--name",
                "ntu60_stage2_full_gru",
            ],
            cwd=repo,
            log=log,
            env=env,
        )
    run_command(
        [
            spec["python"],
            repo / "visualize/draction_visualize.py",
            "--dataset",
            "ntu",
            "--enable-nfm",
            "--input",
            seen_train,
            "--weights",
            weights,
            "--output-dir",
            frames,
            "--max-samples",
            "0",
        ],
        cwd=repo,
        log=log,
        env=env,
    )
    command = [
        spec["python"],
        repo / "tools/generate_teacher_rationales.py",
        "--frames-root",
        frames,
        "--output",
        rationales,
        "--split",
        spec["split"],
        "--model",
        spec["teacher_model"],
        "--api-key-env",
        spec["teacher_api_key_env"],
    ]
    if spec.get("teacher_base_url"):
        command.extend(["--base-url", spec["teacher_base_url"]])
    run_command(command, cwd=repo, log=log, env=env)
    run_command(
        [
            spec["python"],
            repo / "tools/build_crdistill_annotation.py",
            "--rationales",
            rationales,
            "--skeleton-root",
            seen_train,
            "--output",
            root / "annotations/crdistill.jsonl",
        ],
        cwd=repo,
        log=log,
        env=env,
    )
    expected_ids = {
        json.loads(line)["id"] for line in annotation.read_text().splitlines()
    }
    generated = [
        json.loads(line)
        for line in (root / "annotations/crdistill.jsonl").read_text().splitlines()
    ]
    if {item["id"] for item in generated} != expected_ids or len(generated) != len(
        expected_ids
    ):
        raise ValueError(
            "Teacher annotation is incomplete or contains duplicate/out-of-split samples"
        )
    _write_json(
        root / "status.json", {"state": "prepared", "stage": "teacher_rationales"}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/eval/ntu_rgbd_extensions.yaml"
    )
    parser.add_argument(
        "--stage",
        choices=["prepare", "smoke", "1", "2", "teacher", "3", "4", "evaluate"],
        default="prepare",
    )
    args = parser.parse_args()
    config = load_suite(args.config)
    spec, root, repo, env = setup(config)
    try:
        if args.stage == "prepare":
            prepare(config, spec, root, repo, env)
        elif args.stage == "teacher":
            if load_choice(root):
                run_command([
                    spec["python"], ROOT / "scripts/run_skeletonllm_teacher.py",
                    "--config", args.config.resolve(), "--stage", "pipeline",
                ], cwd=repo, log=root / "teacher.log", env=env)
            else:
                teacher(spec, root, repo, env)
        elif args.stage == "evaluate":
            run_command(
                [
                    spec["python"],
                    repo / "eval/test_ntu.py",
                    "--model-path",
                    root / "stage4_merged",
                    "--skeleton-root",
                    root / "test_skeletons",
                    "--output-file",
                    root / "predictions.tsv",
                    "--split",
                    spec["split"],
                    "--render-frames",
                    "12",
                    "--render-size",
                    "448",
                    "--enable-nfm",
                    "--simple-single-gpu",
                    "--save-rendered-frames",
                    "--render-save-root",
                    root / "rendered_frames",
                ],
                cwd=repo,
                log=root / "evaluation.log",
                env=env,
            )
        else:
            train(
                spec,
                root,
                repo,
                env,
                1 if args.stage == "smoke" else int(args.stage),
                args.stage == "smoke",
            )
    except Exception as exc:
        error = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            error = "Training process failed; see the stage training.log"
            log = (
                root
                / ("smoke_stage1" if args.stage == "smoke" else f"stage{args.stage}")
                / "training.log"
            )
            if log.exists():
                messages = [
                    line
                    for line in log.read_text(errors="replace").splitlines()
                    if "Error:" in line
                ]
                if messages:
                    error = messages[-1].removeprefix("[rank0]: ")[:300]
        atomic_json(
            root / "status.json",
            {"state": "blocked", "stage": args.stage, "error": error},
        )
        raise


if __name__ == "__main__":
    main()
