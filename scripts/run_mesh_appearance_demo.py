"""Run a balanced held-out demo using the completed appearance pilot."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import copy
import gc
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json, load_config

ROOT = Path(__file__).resolve().parents[1]


def balanced_subset(manifest, per_class, seed):
    if per_class < 1:
        raise ValueError('per_class must be positive')
    labels = manifest['action_labels']
    groups = {label: defaultdict(list) for label in labels}
    ids = [row['sequence_id'] for row in manifest['clips']]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate source sequence IDs')
    def rank(value):
        return hashlib.sha256(f'{seed}:{value}'.encode()).hexdigest()
    for row in manifest['clips']:
        groups[row['action']][row['subject']].append(row)
    chosen = {}
    for label, subjects in groups.items():
        for rows in subjects.values():
            rows.sort(key=lambda row: rank(row['sequence_id']))
        order = sorted(subjects, key=lambda subject: rank(f'{label}:{subject}'))
        rows = []
        depth = 0
        while len(rows) < per_class:
            layer = [subjects[subject][depth] for subject in order if depth < len(subjects[subject])]
            if not layer:
                raise ValueError(f'Insufficient clips for {label}')
            rows.extend(layer)
            depth += 1
        chosen[label] = rows[:per_class]
    return [chosen[label][i] for i in range(per_class) for label in labels]


@contextmanager
def demo_gpu_lease(config, allowed_pids, minimum_free_gib=22):
    if not 0 < minimum_free_gib <= 24:
        raise ValueError('GPU admission headroom must be explicitly bounded')
    gpu = str(config['physical_gpu'])
    if os.environ.get('CUDA_VISIBLE_DEVICES') != gpu:
        raise ValueError('Incorrect CUDA device mapping')
    lock_path = Path(config['output_root']) / f'gpu-{gpu}.lock'
    with lock_path.open('w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        query = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True)
        uuid, free = [part.strip() for part in query.split(',')]
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
        active = {int(line.split(',')[1]) for line in processes.splitlines() if line.split(',')[0].strip() == uuid}
        if active - set(allowed_pids):
            raise RuntimeError(f'Unexpected GPU {gpu} processes: {sorted(active - set(allowed_pids))}')
        if int(free) < minimum_free_gib * 1024:
            raise RuntimeError(f'GPU {gpu} has only {free} MiB free; task requires {minimum_free_gib} GiB headroom')
        yield


def run(config, per_class, gpu, allowed_pids):
    root = Path(config['output_root'])
    completed = json.loads((root / 'runs/pilot/COMPLETED.json').read_text())
    if completed.get('steps') != config['training']['max_steps']:
        raise ValueError('The configured appearance pilot is not complete')
    best = list((root / 'runs/pilot/best').glob('*.ckpt'))
    if len(best) != 1:
        raise ValueError('Expected one validation-selected checkpoint')
    source = Path(config['data']['test_manifest'])
    manifest = json.loads(source.read_text())
    selected = balanced_subset(manifest, per_class, config['seed'])
    name = f'demo{len(selected)}'
    subset = {**manifest, 'clips': selected, 'samples_per_class': per_class, 'total_clips': len(selected),
              'selected_clips_before_exclusions': len(selected), 'excluded_clips': [],
              'demo_subset': {'name': name, 'seed': config['seed'], 'per_class': per_class,
                              'source_manifest': str(source), 'source_manifest_sha256': file_hash(source),
                              'selection': 'hash-ranked clips; subject round-robin per action',
                              'not_full_benchmark': True}}
    subset_path = root / 'manifests' / f'{name}.json'
    immutable_json(subset_path, subset)
    runtime = copy.deepcopy(config)
    runtime['physical_gpu'] = gpu
    runtime['data']['test_manifest'] = str(subset_path)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    atomic_json(root / 'active_demo.json', {'name': name, 'clips': len(selected), 'classes': len(manifest['action_labels']),
                'per_class': per_class, 'checkpoint': str(best[0]), 'checkpoint_sha256': file_hash(best[0]),
                'physical_gpu': gpu, 'profiles': ['direct', 'fewshot'], 'manifest': str(subset_path)})
    if (root / 'pipeline_error.json').exists():
        error = json.loads((root / 'pipeline_error.json').read_text())
        if error:
            immutable_json(root / 'errors' / f'prior_pipeline_{int(time.time())}.json', error)
        atomic_json(root / 'pipeline_error.json', {})

    def status(stage, state='running'):
        atomic_json(root / 'pipeline_status.json', {'state': state, 'stage': stage, 'physical_gpu': gpu,
                    'scope': name, 'expected_clips': len(selected), 'updated_at': time.time()})
        print(f'{stage}: {state}', flush=True)

    sys.path.insert(0, str(ROOT / 'data_preprocessing/scripts'))
    from cache_ntu_mesh_raster import cache_rasters
    from evaluate_mesh_appearance import evaluate
    from render_mesh_appearance_report import report
    status(f'raster_{name}')
    with demo_gpu_lease(runtime, allowed_pids):
        cache_rasters(runtime, split='test')
        for profile in ('direct', 'fewshot'):
            status(f'evaluate_{name}_{profile}')
            evaluate(runtime, best[0], 'test', profile, evaluation_name=name)
            gc.collect()
            import torch
            torch.cuda.empty_cache()
            report(config)
    status(name, 'complete')
    report(config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--per-class', type=int, default=5)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        run(config, args.per_class, args.gpu, args.allow_gpu_pid)
    except Exception as exc:
        atomic_json(Path(config['output_root']) / 'pipeline_error.json', {'error': str(exc), 'type': type(exc).__name__})
        atomic_json(Path(config['output_root']) / 'pipeline_status.json', {'state': 'failed', 'stage': 'demo', 'physical_gpu': args.gpu})
        raise
