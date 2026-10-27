"""Finish sink screening, freeze the winner, then schedule disjoint confirmation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from motion_understanding.utils.mesh_experiment import (
    atomic_json,
    file_hash,
    immutable_json,
)
from run_ntu_mesh_tome import idle


def read(path):
    return json.loads(Path(path).read_text())


def run(args):
    config = read(args.config)
    root = Path(config["output_root"])
    started = time.monotonic()
    while True:
        statuses = [
            read(root / f"screen_worker_{worker}/status.json")
            for worker in range(config["workers"])
        ]
        atomic_json(
            root / "queue_status.json", {"state": "screening", "workers": statuses}
        )
        if all(s["state"] == "complete" for s in statuses):
            break
        for worker, status in enumerate(statuses):
            pid = int((root / f"screen_worker_{worker}.pid").read_text())
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                if status["state"] != "complete":
                    raise RuntimeError(
                        f"Screen worker {worker} exited before completion; inspect its log"
                    )
        if time.monotonic() - started > 4 * 3600:
            raise TimeoutError("Screening did not complete within four hours")
        time.sleep(10)
    deep_path = calibrate(root, config)
    schedule(deep_path, "screen", root, "deep_sink_screen")
    summary_command = [
        sys.executable,
        "scripts/summarize_ntu_attention_sinks.py",
        "--config",
        str(args.config),
        "--deep-config",
        str(deep_path),
    ]
    subprocess.run([*summary_command, "--phase", "screen", "--select"], check=True)
    selection = read(root / "selection.json")
    best = selection["selected_early_method"]
    budget = 1 if best.endswith("1") else 16 if best.endswith("16") else 4
    final_config = {
        **read(deep_path),
        "output_root": str(
            root
            / (
                "confirmation_focused_v1"
                if args.focused_confirmation
                else "confirmation_v1"
            )
        ),
        "matched_random_budget": budget,
    }
    final_root = Path(final_config["output_root"])
    final_root.mkdir(exist_ok=True)
    final_path = final_root / "config.json"
    immutable_json(final_path, final_config)
    conditions = (
        [best]
        + ([] if args.focused_confirmation else ["late_mesh", "late_deep4"])
        + ([] if best.startswith("random") else ["random_match"])
    )
    immutable_json(
        final_root / "selection.json",
        {
            **selection,
            "conditions": conditions,
            "matched_random_budget": budget,
            "screen_selection_sha256": file_hash(root / "selection.json"),
        },
    )
    schedule(final_path, "confirm", root, "confirmation")
    subprocess.run(
        [
            *summary_command,
            "--confirmation-config",
            str(final_path),
            "--phase",
            "final",
        ],
        check=True,
    )
    atomic_json(
        root / "queue_status.json",
        {"state": "complete", "report": str(final_root / "report/report.html")},
    )


def calibrate(root, config):
    split = read(root / "split.json")
    samples = sorted(root.glob("screen_worker_*/diagnostics/*.pt"))
    if len(samples) != len(split["diagnostic"]):
        raise ValueError(
            "Need every frozen unlabeled diagnostic map before calibration"
        )
    total, counts, frames = None, None, 0
    for path in samples:
        d = torch.load(path, weights_only=True)
        if d["group_mesh"].numel() != 2160:
            raise ValueError("Expected twelve original 180-group grids")
        mesh = d["group_mesh"].reshape(12, 180).numpy()
        score = ((d["scores"][17] + d["scores"][26]) / 2).reshape(12, 180).numpy()
        valid = mesh.any(-1)
        bg = ~mesh[valid]
        part = (score[valid] * bg).sum(0)
        count = bg.sum(0)
        total = part if total is None else total + part
        counts = count if counts is None else counts + count
        frames += int(valid.sum())
    mean = total / np.maximum(counts, 1)
    fraction = counts / frames
    ranking = sorted(range(180), key=lambda i: (fraction[i] < 0.9, -mean[i], i))
    calibration = {
        "groups_per_frame": 180,
        "ranked_indices": ranking,
        "mean_received_attention": mean.tolist(),
        "background_fraction": fraction.tolist(),
        "diagnostic_clips": len(samples),
        "nonblank_frames": frames,
        "layers": [17, 26],
        "rule": "mean incoming mesh-query attention in blocks17/26, background observations only; prioritize positions background in >=90% of diagnostic frames; no response/label use",
        "source_maps_sha256": {str(path): file_hash(path) for path in samples},
    }
    immutable_json(root / "deep_sink_calibration.json", calibration)
    deep_root = root / "deep_sink_extension"
    deep_root.mkdir(exist_ok=True)
    deep_config = {
        **config,
        "output_root": str(deep_root),
        "screen_conditions": [
            "deep1",
            "deep4",
            "deep4_mass",
            "late_deep4",
            "random1",
            "random16",
        ],
        "screen_random_budgets": [1, 16],
        "calibration": calibration,
    }
    deep_path = deep_root / "config.json"
    immutable_json(deep_path, deep_config)
    print("Calibrated sink ranking:", ranking[:8], flush=True)
    return deep_path


def schedule(config_path, phase, queue_root, state):
    config = read(config_path)
    root = Path(config["output_root"])
    pending = list(range(config["workers"]))
    active = {}
    while pending or active:
        for worker, (gpu, process, log) in list(active.items()):
            code = process.poll()
            if code is not None:
                log.close()
                if (
                    code != 0
                    or read(root / f"{phase}_worker_{worker}/status.json")["state"]
                    != "complete"
                ):
                    raise RuntimeError(
                        f"{state} worker {worker} failed; inspect its log"
                    )
                del active[worker]
        for gpu in (0, 1):
            if (
                not pending
                or gpu in [item[0] for item in active.values()]
                or not idle([gpu])
            ):
                continue
            worker = pending.pop(0)
            status_path = root / f"{phase}_worker_{worker}/status.json"
            if status_path.exists() and read(status_path)["state"] == "complete":
                continue
            log = (root / f"{phase}_worker_{worker}.log").open("ab")
            command = [
                sys.executable,
                "scripts/investigate_ntu_deep_sinks.py",
                "--config",
                str(config_path),
                "--phase",
                phase,
                "--worker",
                str(worker),
                "--gpu",
                str(gpu),
            ]
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            active[worker] = (gpu, process, log)
            print(
                f"{state} worker {worker} started on GPU {gpu}, PID {process.pid}",
                flush=True,
            )
        atomic_json(
            queue_root / "queue_status.json",
            {
                "state": state,
                "pending": pending,
                "active": {
                    worker: {"gpu": item[0], "pid": item[1].pid}
                    for worker, item in active.items()
                },
            },
        )
        if pending or active:
            time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--focused-confirmation",
        action="store_true",
        help="Confirm only the strongest early method and matched-budget random control; stage controls remain screening diagnostics",
    )
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        config = read(args.config)
        atomic_json(
            Path(config["output_root"]) / "queue_status.json",
            {"state": "failed", "error": str(exc)},
        )
        raise
