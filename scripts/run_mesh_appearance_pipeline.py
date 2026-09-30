"""Serial, resumable GPU 0 preparation, warmup, pilot, and paired evaluation."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess

from motion_understanding.utils.mesh_experiment import atomic_json, load_config

ROOT = Path(__file__).resolve().parents[1]


def pipeline(config, config_path, precision):
    root = Path(config['output_root'])
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(config['physical_gpu']), 'OMP_NUM_THREADS': '4',
           'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false', 'CUDA_HOME': '/usr/local/cuda-12.8',
           'MAX_JOBS': '4', 'PATH': '/data/yzhanghe/venvs/mesh-appearance/bin:/usr/local/cuda-12.8/bin:' + os.environ['PATH']}

    def run(name, script, *args):
        atomic_json(root / 'pipeline_status.json', {'state': 'running', 'stage': name, 'physical_gpu': config['physical_gpu']})
        command = [config['python'], str(ROOT / script), '--config', str(config_path), *map(str, args)]
        with (logs / f'{name}.log').open('a') as log:
            print('Launching', name, flush=True)
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    with (root / 'pipeline.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run('inventory', 'data_preprocessing/scripts/prepare_ntu_mesh_training.py', '--stage', 'inventory')
        if not (root / f'smoke_{precision}.json').exists():
            run('qwen_smoke', 'scripts/train_mesh_appearance.py', '--stage', 'smoke', '--precision', precision)
        run('prepare_warmup', 'data_preprocessing/scripts/prepare_ntu_mesh_training.py', '--stage', 'prepare', '--limit', 32)
        run('raster_warmup', 'data_preprocessing/scripts/cache_ntu_mesh_raster.py', '--limit', 32)
        run('warmup', 'scripts/train_mesh_appearance.py', '--stage', 'warmup', '--precision', precision)
        run('prepare_pilot', 'data_preprocessing/scripts/prepare_ntu_mesh_training.py', '--stage', 'prepare')
        run('raster_pilot', 'data_preprocessing/scripts/cache_ntu_mesh_raster.py')
        run('pilot', 'scripts/train_mesh_appearance.py', '--stage', 'train', '--precision', precision)
        best = sorted((root / 'runs/pilot/best').glob('*.ckpt'))
        if len(best) != 1:
            raise ValueError('Expected exactly one validation-selected checkpoint')
        run('raster_test', 'data_preprocessing/scripts/cache_ntu_mesh_raster.py', '--split', 'test')
        for profile in ('direct', 'fewshot'):
            run(f'evaluate_{profile}', 'scripts/evaluate_mesh_appearance.py', '--checkpoint', best[0],
                '--split', 'test', '--profile', profile, '--precision', precision)
        atomic_json(root / 'pipeline_status.json', {'state': 'complete', 'physical_gpu': config['physical_gpu']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--precision', choices=['bf16', 'nf4'], required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        pipeline(config, args.config.resolve(), args.precision)
    except Exception as exc:
        atomic_json(Path(config['output_root']) / 'pipeline_error.json', {'error': str(exc), 'type': type(exc).__name__})
        raise
