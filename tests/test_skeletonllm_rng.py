from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch


def wrapper():
    path = Path(__file__).resolve().parents[1] / 'scripts/skeletonllm_train_entrypoint.py'
    spec = importlib.util.spec_from_file_location('rng_entrypoint', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_numpy_rng_allowlist_is_scoped_and_restores_exact_state(tmp_path):
    path = tmp_path / 'rng_state.pth'
    rng = np.random.RandomState(42)
    torch.save({'numpy': rng.get_state(), 'cpu': torch.get_rng_state()}, path)
    before = set(torch.serialization.get_safe_globals())
    with wrapper().numpy_rng_compatibility():
        loaded = torch.load(path, weights_only=True)
    assert set(torch.serialization.get_safe_globals()) == before
    restored = np.random.RandomState()
    restored.set_state(loaded['numpy'])
    np.testing.assert_array_equal(restored.randint(1000, size=20), rng.randint(1000, size=20))


def test_trainer_rng_method_is_restored_after_context():
    from transformers import Trainer
    original = Trainer._load_rng_state
    with wrapper().trainer_rng_compatibility():
        assert Trainer._load_rng_state is not original
    assert Trainer._load_rng_state is original
