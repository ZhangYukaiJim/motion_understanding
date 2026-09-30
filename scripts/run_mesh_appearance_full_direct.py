"""Evaluate the complete NTU held-out set with Direct prompts on gray/learned meshes."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json, load_config
from run_mesh_appearance_demo import demo_gpu_lease

ROOT = Path(__file__).resolve().parents[1]


def full_test_manifest(path):
    manifest = json.loads(path.read_text())
    rows = manifest['clips']
    ids = [row['sequence_id'] for row in rows]
    if manifest.get('samples_per_class') != 0 or manifest.get('demo_subset'):
        raise ValueError('Full Direct evaluation requires the full-test manifest, not a subset')
    if not ids or len(set(ids)) != len(ids) or manifest['total_clips'] != len(rows):
        raise ValueError('Full-test manifest has inconsistent or duplicate clip counts')
    if {row['action'] for row in rows} != set(manifest['action_labels']):
        raise ValueError('Full-test class coverage is inconsistent')
    return manifest


def run(config, gpu, allowed_pids):
    root = Path(config['output_root'])
    source = Path(config['data']['test_manifest'])
    manifest = full_test_manifest(source)
    complete = json.loads((root / 'runs/pilot/COMPLETED.json').read_text())
    if complete['steps'] != config['training']['max_steps']:
        raise ValueError('Appearance pilot is not complete')
    best = list((root / 'runs/pilot/best').glob('*.ckpt'))
    if len(best) != 1:
        raise ValueError('Expected one validation-selected appearance checkpoint')
    contract = {'scope': 'test', 'profiles': ['direct'], 'conditions': ['gray', 'learned'],
                'clips': len(manifest['clips']), 'manifest': str(source), 'manifest_sha256': file_hash(source),
                'checkpoint': str(best[0]), 'checkpoint_sha256': file_hash(best[0]),
                'model': config['model'], 'full_benchmark': True}
    immutable_json(root / 'full_direct_job.json', contract)
    runtime = copy.deepcopy(config)
    runtime['physical_gpu'] = gpu
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    atomic_json(root / 'active_evaluation.json', {**contract, 'physical_gpu': gpu})
    if (root / 'pipeline_error.json').exists():
        previous = json.loads((root / 'pipeline_error.json').read_text())
        if previous:
            atomic_json(root / 'errors' / f'before_full_direct_{time.time_ns()}.json', previous)
        atomic_json(root / 'pipeline_error.json', {})

    def status(stage, state='running'):
        atomic_json(root / 'pipeline_status.json', {'state': state, 'stage': stage, 'physical_gpu': gpu,
                    'scope': 'test', 'expected_clips': len(manifest['clips']), 'profiles': ['direct'],
                    'updated_at': time.time()})
        print(f'{stage}: {state}', flush=True)

    sys.path.insert(0, str(ROOT / 'data_preprocessing/scripts'))
    from cache_ntu_mesh_raster import cache_rasters
    from evaluate_mesh_appearance import evaluate
    from render_mesh_appearance_report import report
    status('raster_full_test')
    with demo_gpu_lease(runtime, allowed_pids):
        cache_rasters(runtime, split='test')
        status('evaluate_full_direct')
        evaluate(runtime, best[0], 'test', 'direct')
    status('full_direct', 'complete')
    report(config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        run(config, args.gpu, args.allow_gpu_pid)
    except Exception as exc:
        atomic_json(Path(config['output_root']) / 'pipeline_error.json', {'error': str(exc), 'type': type(exc).__name__})
        atomic_json(Path(config['output_root']) / 'pipeline_status.json', {'state': 'failed', 'stage': 'full_direct', 'physical_gpu': args.gpu})
        raise
