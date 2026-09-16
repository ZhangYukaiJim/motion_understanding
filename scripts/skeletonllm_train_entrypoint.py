"""Run upstream training with explicit distributed cleanup before Python teardown."""

from __future__ import annotations

from pathlib import Path
import runpy
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: skeletonllm_train_entrypoint.py UPSTREAM_SCRIPT [ARGS...]"
        )
    target = Path(sys.argv[1]).resolve()
    sys.argv = [str(target), *sys.argv[2:]]
    sys.path.insert(0, str(target.parent))
    try:
        runpy.run_path(str(target), run_name="__main__")
    finally:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
