"""Small provenance and process guards for the isolated appearance experiment."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

import yaml


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'.{os.getpid()}.part')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    root = Path(config['output_root']).resolve()
    for protected in (Path('/data/yzhanghe/ntu_rgbd_60_full_benchmark'),
                      Path('/data/yzhanghe/ntu_rgbd_60_extensions_20260910'),
                      Path('/data/yzhanghe/ntu_archives')):
        if root == protected or root in protected.parents or protected in root.parents:
            raise ValueError('Appearance outputs must not overlap existing experiments')
    config['output_root'] = str(root)
    return config


def immutable_json(path, value):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'Immutable contract changed: {path}')
    if not path.exists():
        atomic_json(path, value)


@contextmanager
def gpu_lease(config):
    gpu = str(config['physical_gpu'])
    if os.environ.get('CUDA_VISIBLE_DEVICES') != gpu:
        raise ValueError(f'CUDA_VISIBLE_DEVICES must be exactly {gpu}')
    root = Path(config['output_root'])
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'gpu.lock').open('w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        uuid = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
        if any(line.split(',')[0].strip() == uuid for line in processes.splitlines()):
            raise RuntimeError(f'GPU {gpu} is busy; refusing to compete with another process')
        yield
