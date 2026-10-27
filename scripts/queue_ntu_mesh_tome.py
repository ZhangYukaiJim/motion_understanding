"""Wait for idle GPUs, run parity/performance and NTU ToMe accuracy, then plot.

Never stop another GPU process. Freeze executable source before waiting so
later workspace edits cannot silently change the queued experiment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from motion_understanding.utils.mesh_experiment import (
    atomic_json,
    file_hash,
    immutable_json,
)


REPO = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def gpu_state():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    state = {
        int(row.split(",")[0]): {
            "uuid": row.split(",")[1].strip(),
            "memory_mib": int(row.split(",")[2]),
            "pids": [],
        }
        for row in rows.splitlines()
    }
    for line in processes.splitlines():
        uuid, pid = [v.strip() for v in line.split(",")]
        for item in state.values():
            if item["uuid"] == uuid:
                item["pids"].append(int(pid))
    return state


def available(item, maximum):
    return not item["pids"] and item["memory_mib"] <= maximum


def verify_snapshot(root):
    manifest = json.loads((root / "snapshot_manifest.json").read_text())
    for relative, digest in manifest.items():
        if file_hash(root / "code_snapshot" / relative) != digest:
            raise ValueError(f"Frozen source changed: {relative}")


def verify_preflight_inputs(root):
    receipt = json.loads((root / "preflight.json").read_text())
    if receipt["state"] != "complete":
        raise ValueError("Input preflight incomplete")
    for path, digest in receipt["inputs"].items():
        if file_hash(path) != digest:
            raise ValueError(f"Input contract or baseline changed while queued: {path}")
    reference = root / "historical_performance_reference.json"
    if reference.exists():
        for path, digest in json.loads(reference.read_text())["inputs"].items():
            if file_hash(path) != digest:
                raise ValueError(f"Historical performance changed while queued: {path}")


def prepare(args):
    config = json.loads(args.config.read_text())
    from motion_understanding.inference.qwen_mesh_tome import conditions

    conditions(config["budgets"])
    from motion_understanding.inference.ntu_mesh_tome_evaluation import (
        performance_conditions,
    )

    performance_conditions(config)
    if (
        not 1 <= config["workers"] <= 2
        or config.get("placement", "two_gpu") not in ("single_gpu", "two_gpu")
        or config["warmups"] < 1
        or config["repeats"] < 3
        or not 1 <= config["poll_seconds"] <= 60
        or config["idle_seconds"] < config["poll_seconds"]
    ):
        raise ValueError("Invalid queue/benchmark settings")
    root = Path(config["output_root"]).resolve()
    if root == REPO or root in REPO.parents:
        raise ValueError("Output root overlaps repository")
    for name in ("source_root", "pilot_root", "model_path"):
        protected = Path(config[name]).resolve()
        if root == protected or root in protected.parents or protected in root.parents:
            raise ValueError("Output root overlaps historical input/model assets")
    root.mkdir(parents=True, exist_ok=args.resume)
    immutable_json(root / "config.json", config)
    if config.get("historical_performance_root"):
        from tome_performance_reference import audit_reference

        immutable_json(
            root / "historical_performance_reference.json", audit_reference(config)
        )
    snapshot = root / "code_snapshot"
    if not snapshot.exists():
        snapshot.mkdir()
        for folder in ("src", "scripts", "tests", "configs"):
            shutil.copytree(
                REPO / folder,
                snapshot / folder,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        for name in ("pyproject.toml", "uv.lock", ".python-version", "AGENTS.md"):
            shutil.copy2(REPO / name, snapshot / name)
        manifest = {
            str(p.relative_to(snapshot)): file_hash(p)
            for p in sorted(snapshot.rglob("*"))
            if p.is_file()
        }
        atomic_json(root / "snapshot_manifest.json", manifest)
    verify_snapshot(root)
    runtime = {
        "interpreter": sys.executable,
        "repo": str(REPO),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=REPO, text=True
        ),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
    }
    if (root / "runtime.json").exists():
        recorded = json.loads((root / "runtime.json").read_text())
        if any(
            runtime[key] != recorded[key] for key in ("interpreter", "ld_library_path")
        ):
            raise ValueError("Queued interpreter or driver library path changed")
    else:
        atomic_json(root / "runtime.json", runtime)
    reused = getattr(args, "reuse_preflight", None)
    if reused is not None and not (root / "preflight.json").exists():
        prior_root = Path(reused).resolve()
        prior_config = json.loads((prior_root / "config.json").read_text())
        if any(
            config[key] != prior_config[key]
            for key in ("source_root", "pilot_root", "model_path")
        ):
            raise ValueError("Reused preflight has different dataset/checkpoint paths")
        verify_preflight_inputs(prior_root)
        source_root = Path(config["source_root"])
        source = json.loads((source_root / "source_contract.json").read_text())
        receipt = json.loads((prior_root / "preflight.json").read_text())
        if (
            file_hash(source["source_manifest"]) != receipt["source_manifest_sha256"]
            or file_hash(source_root / "source_reference/frame_inventory.json")
            != receipt["inventory_sha256"]
            or receipt["clips"] != 3291
            or receipt["frames"] != 39492
        ):
            raise ValueError("Reused preflight manifest or frame inventory differs")
        # Raw source images are still checked against that inventory per clip;
        # checkpoint files are freshly verified before every model load.
        atomic_json(
            root / "preflight.json",
            {
                **receipt,
                "verification_reused_from": str(prior_root),
                "reused_receipt_sha256": file_hash(prior_root / "preflight.json"),
                "inputs_rechecked_at": now(),
            },
        )
    if not (root / "preflight.json").exists():
        atomic_json(
            root / "queue_status.json",
            {
                "state": "preflighting",
                "verified_frames": 0,
                "queue_pid": os.getpid(),
                "updated_at": now(),
            },
        )
        # Read-only full inventory and checkpoint audit; no GPU model loading.
        from motion_understanding.inference.ntu_mesh_token_drop_evaluation import (
            validate_manifest,
        )
        from run_ntu_mesh_token_drop import check_model

        source_root = Path(config["source_root"])
        source = json.loads((source_root / "source_contract.json").read_text())
        manifest_file = Path(source["source_manifest"])
        if file_hash(manifest_file) != source["source_manifest_sha256"]:
            raise ValueError("Source manifest hash differs")
        clips = validate_manifest(json.loads(manifest_file.read_text()))
        inventory = source_root / "source_reference/frame_inventory.json"
        if file_hash(inventory) != source["inventory_sha256"]:
            raise ValueError("Source inventory hash differs")
        frame_inventory = json.loads(inventory.read_text())
        for index, item in enumerate(frame_inventory):
            path = source_root / "source_artifacts" / item["path"]
            if not path.is_file() or file_hash(path) != item["sha256"]:
                raise ValueError(f"Original frame missing or changed: {path}")
            if (index + 1) % 1000 == 0:
                atomic_json(
                    root / "queue_status.json",
                    {
                        "state": "preflighting",
                        "verified_frames": index + 1,
                        "total_frames": len(frame_inventory),
                        "updated_at": now(),
                    },
                )
        check_model(Path(config["model_path"]), source["hf_model_manifest"])
        pilot = Path(config["pilot_root"])
        baseline = source_root / "four_conditions_v1/predictions.jsonl"
        pilot_hashes = json.loads((pilot / "source_frame_hashes.json").read_text())
        for relative, digest in pilot_hashes.items():
            if file_hash(pilot / "source_artifacts" / relative) != digest:
                raise ValueError("Pilot source frame changed")
        required = [
            pilot / "source_contract.json",
            pilot / "source_frame_hashes.json",
            pilot / "paired_direct_v2/contract.json",
            pilot / "paired_direct_v2/predictions.jsonl",
            baseline,
            source_root / "four_conditions_v1/contract.json",
        ]
        receipts = {str(path): file_hash(path) for path in required}
        atomic_json(
            root / "preflight.json",
            {
                "state": "complete",
                "clips": len(clips),
                "frames": len(json.loads(inventory.read_text())),
                "source_manifest_sha256": file_hash(manifest_file),
                "inventory_sha256": file_hash(inventory),
                "model_files_hash_verified": True,
                "all_source_frame_hashes_verified": True,
                "inputs": receipts,
                "completed_at": now(),
            },
        )
    verify_preflight_inputs(root)
    return config, root


def launch(config, root, stage, gpu=0, worker_index=0):
    verify_snapshot(root)
    verify_preflight_inputs(root)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root / "code_snapshot/src")
    environment["PYTHONHASHSEED"] = "0"
    runtime = json.loads((root / "runtime.json").read_text())
    command = [
        runtime["interpreter"],
        str(root / "code_snapshot/scripts/run_ntu_mesh_tome.py"),
        "--config",
        str(root / "config.json"),
        "--stage",
        stage,
        "--gpu",
        str(gpu),
    ]
    name = (
        "performance" if stage == "performance" else f"accuracy_worker_{worker_index}"
    )
    if stage == "accuracy":
        command.extend(
            [
                "--workers",
                str(config["workers"]),
                "--worker-index",
                str(worker_index),
            ]
        )
    with (root / f"{name}.log").open("a") as log:
        process = subprocess.Popen(
            command,
            cwd=root / "code_snapshot",
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    atomic_json(
        root / f"{name}_launch.json",
        {
            "pid": process.pid,
            "command": command,
            "physical_gpu": gpu,
            "worker_index": worker_index if stage == "accuracy" else None,
            "created_at": now(),
        },
    )
    return process


def complete(root, folder):
    path = root / folder / "status.json"
    return path.exists() and json.loads(path.read_text())["state"] == "complete"


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Use physical GPUs 0/1 with CUDA_VISIBLE_DEVICES unset")
    config, root = prepare(args)
    if args.prepare_only:
        atomic_json(
            root / "queue_status.json", {"state": "prepared", "updated_at": now()}
        )
        print(root, flush=True)
        return
    lock = (root / "queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Advisory locks coordinate other copies of this launcher; NVML protects
    # existing external jobs. No scheduler-level exclusive reservation exists.
    gpu_locks, processes, process_gpus, idle_since = {}, {}, {}, {}
    eligible = config.get("eligible_gpus", [0, 1])
    if (
        not eligible
        or len(set(eligible)) != len(eligible)
        or any(gpu not in (0, 1) for gpu in eligible)
    ):
        raise ValueError("Require eligible physical GPUs 0 and/or 1")

    def acquire(gpus):
        acquired = []
        for gpu in gpus:
            if gpu in gpu_locks:
                for handle in acquired:
                    handle.close()
                return False
            handle = (root.parent / f"gpu_{gpu}.lock").open("w")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                for held in acquired:
                    held.close()
                return False
            acquired.append(handle)
        gpu_locks.update(zip(gpus, acquired))
        return True

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Queue stopped by signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            for name, process in list(processes.items()):
                code = process.poll()
                if code is not None:
                    if code != 0 or not complete(root, name):
                        raise RuntimeError(
                            f"{name} failed (exit {code}); see {root / (name + '.log')}"
                        )
                    del processes[name]
                    for gpu in process_gpus.pop(name):
                        gpu_locks.pop(gpu).close()
            if complete(root, "performance") and all(
                complete(root, f"accuracy_worker_{index}")
                for index in range(config["workers"])
            ):
                break
            state = gpu_state()  # Query failures stop explicitly; never assume idle.
            current = time.monotonic()
            for gpu in eligible:
                if gpu not in gpu_locks and available(
                    state[gpu], config["maximum_idle_memory_mib"]
                ):
                    idle_since.setdefault(gpu, current)
                else:
                    idle_since.pop(gpu, None)
            free = [
                gpu
                for gpu in eligible
                if gpu in idle_since
                and current - idle_since[gpu] >= config["idle_seconds"]
            ]
            if not complete(root, "performance"):
                selected_file = root / "performance_placement.json"
                if selected_file.exists():
                    targets = json.loads(selected_file.read_text())["gpu_indices"]
                else:
                    targets = (
                        free[:1]
                        if config.get("placement", "two_gpu") == "single_gpu"
                        else [0, 1]
                    )
                if (
                    "performance" not in processes
                    and targets
                    and all(gpu in free for gpu in targets)
                    and acquire(targets)
                ):
                    immutable_json(
                        selected_file,
                        {
                            "gpu_indices": targets,
                            "placement": config.get("placement", "two_gpu"),
                        },
                    )
                    processes["performance"] = launch(
                        config, root, "performance", targets[0]
                    )
                    process_gpus["performance"] = targets
                    for gpu in targets:
                        idle_since.pop(gpu, None)
            if complete(root, "performance") or config.get(
                "overlap_accuracy_with_performance", False
            ):
                for gpu in free:
                    if gpu in gpu_locks:
                        continue
                    # A pending performance stage retains its pinned GPU, so
                    # resume cannot strand it behind a long accuracy partition.
                    placement_file = root / "performance_placement.json"
                    if (
                        not complete(root, "performance")
                        and placement_file.exists()
                        and gpu in json.loads(placement_file.read_text())["gpu_indices"]
                    ):
                        continue
                    # Partitions are independent of physical GPU IDs. One GPU
                    # can finish every partition sequentially; a second is optional.
                    for index in range(config["workers"]):
                        name = f"accuracy_worker_{index}"
                        if name in processes or complete(root, name):
                            continue
                        contract_file = root / name / "contract.json"
                        if contract_file.exists() and json.loads(
                            contract_file.read_text()
                        )["model"]["device_map"] != {"": gpu}:
                            continue  # Preserve placement on a partially completed worker.
                        if not acquire([gpu]):
                            break
                        processes[name] = launch(
                            config, root, "accuracy", gpu, worker_index=index
                        )
                        process_gpus[name] = [gpu]
                        idle_since.pop(gpu, None)
                        break
            status = {
                "state": "running" if processes else "waiting_for_idle_gpus",
                "queue_pid": os.getpid(),
                "processes": {name: p.pid for name, p in processes.items()},
                "gpu_state": state,
                "updated_at": now(),
                "performance_complete": complete(root, "performance"),
                "process_gpu_indices": process_gpus,
                "placement": config.get("placement", "two_gpu"),
                "accuracy_partitions": config["workers"],
            }
            atomic_json(root / "queue_status.json", status)
            print(json.dumps(status), flush=True)
            time.sleep(config["poll_seconds"])
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(root / "code_snapshot/src")
        with (root / "summary.log").open("a") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(root / "code_snapshot/scripts/summarize_ntu_mesh_tome.py"),
                    "--config",
                    str(root / "config.json"),
                ],
                cwd=root / "code_snapshot",
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        atomic_json(
            root / "queue_status.json",
            {
                "state": "complete",
                "report": str(root / "report/report.html"),
                "completed_at": now(),
            },
        )
    except BaseException as error:
        # Stop only children launched by this queue, never external jobs.
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        atomic_json(
            root / "queue_status.json",
            {"state": "failed", "error": repr(error), "updated_at": now()},
        )
        raise
    finally:
        for handle in gpu_locks.values():
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--reuse-preflight",
        type=Path,
        help="Reuse a completed unchanged input audit; still check per-clip frames and checkpoint files in workers",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
