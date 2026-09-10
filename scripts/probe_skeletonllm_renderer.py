"""Measure a real forward/backward of the paper-size trainable renderer on GPU 1."""

import argparse
import contextlib
import json
from pathlib import Path
import sys
import time

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--skeleton", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offload-activations", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from skeletonllm.model.skeletonllm_chat.modeling_internvl_chat import (
        Skeleton3DGSRendererModule,
    )

    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = {
        "frames": 12,
        "resolution": 448,
        "trainable_renderer": True,
        "enable_nfm": True,
        "offload_activations": args.offload_activations,
        "includes_vlm": False,
    }
    try:
        renderer = Skeleton3DGSRendererModule(
            448, 448, num_line_samples=10, target_num_frames=12, enable_nfm=True
        )
        inner = renderer._ensure_renderer(torch.device("cuda:0"))
        result["temporal_gru"] = inner.use_temporal_gru
        with (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if args.offload_activations
            else contextlib.nullcontext()
        ):
            images = renderer(str(args.skeleton), device=torch.device("cuda:0"))
            loss = images.square().mean()
            loss.backward()
        parameters = [
            p for p in renderer.parameters() if p.requires_grad and p.grad is not None
        ]
        result.update(
            state="passed",
            loss=loss.item(),
            parameters_with_grad=len(parameters),
            all_gradients_finite=all(
                torch.isfinite(p.grad).all().item() for p in parameters
            ),
        )
    except Exception as exc:
        result.update(state="failed", error=f"{type(exc).__name__}: {exc}")
    result["elapsed_seconds"] = time.perf_counter() - started
    result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    result["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["state"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
