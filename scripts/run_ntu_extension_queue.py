"""Serial GPU-1 experiment queue with logs, progress reports and independent failures."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_preprocessing/scripts"))
from run_ntu_extensions import (  # noqa: E402
    BACKGROUND_CONTEXT,
    atomic_json,
    load_suite,
    plans,
    report,
)


def run_job(config, job_id, command, env):
    root = Path(config["output_root"])
    log = root / "logs" / f"{job_id}.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as handle:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT
        )
        try:
            while process.poll() is None:
                atomic_json(
                    root / "queue_status.json",
                    {
                        "state": "running",
                        "job": job_id,
                        "pid": process.pid,
                        "log": str(log),
                        "updated_at": time.time(),
                    },
                )
                report(config)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            process.terminate()
            process.wait()
            raise
    result = {
        "job": job_id,
        "exit_code": process.returncode,
        "log": str(log),
        "finished_at": time.time(),
    }
    with (root / "queue_history.jsonl").open("a") as handle:
        handle.write(json.dumps(result) + "\n")
    if process.returncode and job_id in {job["id"] for job in plans(config)}:
        atomic_json(root / "runs" / job_id / "status.json", {
            "state": "failed", "error": f"Process exited {process.returncode}; see {log.name}",
        })
    report(config)
    return process.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/eval/ntu_rgbd_extensions.yaml"
    )
    parser.add_argument(
        "--section",
        choices=["ablations", "background", "training", "all"],
        default="all",
    )
    args = parser.parse_args()
    config = load_suite(args.config)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(config["physical_gpu"]),
        "EGL_DEVICE_ID": str(config["physical_gpu"]),
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
    }
    root = Path(config["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "gpu_queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = []
        if args.section in ("all", "ablations"):
            ordered = sorted(
                [j for j in plans(config) if j["condition"] == "mesh_only"],
                key=lambda j: (
                    ["qwen3_8_27b", "qwen3_5_9b", "internvl3_8b"].index(j["model_key"]),
                    ["cot_fewshot", "cot", "fewshot", "direct"].index(j["profile"]),
                ),
            )
            for job in ordered:
                command = [
                    sys.executable,
                    str(ROOT / "data_preprocessing/scripts/run_ntu_extensions.py"),
                    "--config",
                    str(args.config),
                    "--stage",
                    "infer",
                    "--run",
                    job["id"],
                ]
                if not run_job(config, job["id"], command, env):
                    failures.append(job["id"])
        if args.section in ("all", "background"):
            prepare_command = [
                sys.executable,
                str(ROOT / "data_preprocessing/scripts/prepare_ntu_backgrounds.py"),
                "--config",
                str(args.config),
                "--stage",
                "all",
            ]
            if run_job(config, "prepare_background", prepare_command, env):
                for job in [
                    j for j in plans(config) if j["condition"] in BACKGROUND_CONTEXT
                ]:
                    command = [
                        sys.executable,
                        str(ROOT / "data_preprocessing/scripts/run_ntu_extensions.py"),
                        "--config",
                        str(args.config),
                        "--stage",
                        "infer",
                        "--run",
                        job["id"],
                    ]
                    if not run_job(config, job["id"], command, env):
                        failures.append(job["id"])
            else:
                failures.append("prepare_background")
        if args.section in ("all", "training"):
            stages = ["1", "2", "teacher", "3", "4", "evaluate"]
            for stage in stages:
                command = [
                    sys.executable,
                    str(ROOT / "scripts/run_skeletonllm_reproduction.py"),
                    "--config",
                    str(args.config),
                    "--stage",
                    stage,
                ]
                if not run_job(config, f"skeletonllm_{stage}", command, env):
                    failures.append(f"skeletonllm_{stage}")
                    break
            else:
                command = [
                    sys.executable,
                    str(ROOT / "scripts/import_skeletonllm_benchmark.py"),
                    "--config",
                    str(args.config),
                ]
                if not run_job(config, "skeletonllm_import", command, env):
                    failures.append("skeletonllm_import")
        atomic_json(
            root / "queue_status.json",
            {
                "state": "complete" if not failures else "finished_with_failures",
                "failures": failures,
            },
        )


if __name__ == "__main__":
    main()
