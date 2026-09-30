"""Run upstream training with explicit distributed cleanup before Python teardown."""

from __future__ import annotations
from contextlib import contextmanager

from pathlib import Path
import runpy
import sys


@contextmanager
def numpy_rng_compatibility():
    import numpy as np
    import torch

    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    with torch.serialization.safe_globals(allowed):
        yield


@contextmanager
def trainer_rng_compatibility():
    from transformers import Trainer

    original = Trainer._load_rng_state
    def restore(self, checkpoint):
        with numpy_rng_compatibility():
            return original(self, checkpoint)
    Trainer._load_rng_state = restore
    try:
        yield
    finally:
        Trainer._load_rng_state = original


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: skeletonllm_train_entrypoint.py UPSTREAM_SCRIPT [ARGS...]"
        )
    target = Path(sys.argv[1]).resolve()
    sys.argv = [str(target), *sys.argv[2:]]
    sys.path.insert(0, str(target.parent))
    try:
        with trainer_rng_compatibility():
            runpy.run_path(str(target), run_name="__main__")
    finally:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
