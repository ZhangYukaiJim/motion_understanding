"""Audit a fully saved stage after NCCL teardown failure; never infer completion from files alone."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_preprocessing/scripts"))
from run_ntu_extensions import atomic_json, file_hash, load_suite  # noqa: E402


def finished_state(output):
    state = json.loads((output / "trainer_state.json").read_text())
    args = json.loads((output / "training_args.json").read_text())
    metrics = json.loads((output / "train_results.json").read_text())
    if (
        state["global_step"] <= 0
        or state["global_step"] != state["max_steps"]
        or state["epoch"] < args["num_train_epochs"]
        or metrics["epoch"] < args["num_train_epochs"]
        or not math.isfinite(metrics["train_loss"])
    ):
        raise ValueError(
            "Stage did not complete the configured training steps and epochs"
        )
    if not any(
        row.get("step") == state["global_step"] and "train_loss" in row
        for row in state["log_history"]
    ):
        raise ValueError("Missing final trainer metrics")
    return state, metrics


def audit(output):
    state, metrics = finished_state(output)
    log = (output / "training.log").read_text(errors="replace")
    if (
        "Training completed." not in log
        or "NCCL watchdog hang" not in log
        or log.rfind("NCCL watchdog hang") < log.rfind("Training completed.")
    ):
        raise ValueError(
            "Recovery only handles a documented post-training NCCL teardown failure"
        )
    if "NaN detected in nfm" in log or "'loss': nan" in log:
        raise ValueError("Non-finite training was logged; recovery refused")
    config = json.loads((output / "config.json").read_text())
    if not config.get("use_skeleton") or config.get("use_llm_lora", 0):
        raise ValueError("Recovery supports only full, non-LoRA stage 1/2 checkpoints")
    index = json.loads((output / "model.safetensors.index.json").read_text())
    last = output / f"checkpoint-{state['global_step']}"
    checkpoint_state = json.loads((last / "trainer_state.json").read_text())
    if checkpoint_state["global_step"] != state["global_step"]:
        raise ValueError("Final and epoch checkpoint steps differ")
    checkpoint_index = json.loads((last / "model.safetensors.index.json").read_text())
    if checkpoint_index != index:
        raise ValueError("Final and epoch checkpoint weight indexes differ")
    hashes = {}
    names = set()
    tensor_bytes = 0
    torch.set_num_threads(4)
    for shard in sorted(set(index["weight_map"].values())):
        path = output / shard
        digest = file_hash(path)
        if digest != file_hash(last / shard):
            raise ValueError(f"Final/epoch checkpoint shard checksum mismatch: {shard}")
        hashes[shard] = digest
        with safe_open(path, framework="pt", device="cpu") as handle:
            expected = {
                name
                for name, filename in index["weight_map"].items()
                if filename == shard
            }
            if set(handle.keys()) != expected:
                raise ValueError(f"Shard tensor names disagree with index: {shard}")
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                    raise ValueError(f"Non-finite saved tensor: {name}")
                tensor_bytes += tensor.numel() * tensor.element_size()
                names.add(name)
        print(f"Verified {shard}: checksums match, all tensors finite", flush=True)
    if tensor_bytes != index["metadata"]["total_size"]:
        raise ValueError("Checkpoint tensor byte count differs from index metadata")
    for required in ("temporal_gru", "nfm", "mlp1"):
        if not any(required in name for name in names):
            raise ValueError(f"Missing trained module: {required}")
    return {
        "state": "verified_complete",
        "recovered_at": datetime.now(timezone.utc).isoformat(),
        "reason": "post_training_nccl_teardown_failure",
        "output": str(output),
        "global_step": state["global_step"],
        "epoch": state["epoch"],
        "metrics": metrics,
        "tensor_count": len(names),
        "tensor_bytes": tensor_bytes,
        "weights_sha256": hashes,
        "log_sha256": file_hash(output / "training.log"),
        "trainer_state_sha256": file_hash(output / "trainer_state.json"),
        "all_tensors_finite": True,
        "identical_to_epoch_checkpoint": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/eval/ntu_rgbd_extensions.yaml"
    )
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
    parser.add_argument("--mark-complete", action="store_true")
    args = parser.parse_args()
    config = load_suite(args.config)
    root = Path(config["output_root"]) / "skeletonllm"
    output = root / f"stage{args.stage}"
    if (output / "COMPLETED.json").exists():
        raise ValueError("Stage already has a completion marker; refusing to overwrite")
    result = audit(output)
    atomic_json(output / "recovery_audit.json", result)
    if args.mark_complete:
        atomic_json(
            output / "COMPLETED.json",
            {
                "stage": args.stage,
                "smoke_only": False,
                "recovered": True,
                "audit": str(output / "recovery_audit.json"),
            },
        )
        atomic_json(
            root / "status.json",
            {
                "state": "stage_complete",
                "stage": f"stage{args.stage}",
                "recovered": True,
            },
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
