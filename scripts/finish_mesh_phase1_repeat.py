"""Finish measurement for a completed Phase 1 checkpoint after evaluator recovery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import time

import torch

from mesh_phase1_measurements import measure
from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint
from run_mesh_accuracy import ReadOnlyRasters, append, controls, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--kind', choices=['per_clip', 'shared'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', action='append', type=int, default=[])
    args = parser.parse_args()
    config = json.loads((args.root / 'config.json').read_text())
    config = {**config, 'physical_gpu': args.gpu}
    _, manifest = load_manifest(args.root, 'tiny')
    folder = args.root / 'phase1' / f'{args.kind}_seed{args.seed}_steps{args.steps}_curves_v2'
    checkpoint = folder / 'final.ckpt'
    contract = json.loads((folder / 'contract.json').read_text())
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if (folder / 'COMPLETED.json').exists():
        raise RuntimeError(f'Trial is already complete: {folder}')
    failure = {'trial_id': folder.name, 'state': 'recovered_after_evaluator_failure',
               'failure': 'measure() mixed CPU provider colors with GPU raster cache',
               'checkpoint_sha256': file_hash(checkpoint),
               'recovery_command': shlex.join(__import__('sys').argv)}
    atomic_json(folder / 'EVALUATOR_FAILURE.json', failure)
    with demo_gpu_lease(config, args.allow_gpu_pid):
        tables, metadata, vertices, faces = controls(config)
        host = QwenCandidateAction(config['model'])
        module = MeshOverfitModule(vertices, faces, host, manifest['action_labels'],
                                   [r['id'] for r in manifest['clips']], config, args.kind,
                                   fingerprint(contract), folder)
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        module.load_state_dict(payload['state_dict'], strict=True)
        module.appearance.to(host.device).eval()
        dataset = ReadOnlyRasters(config['baseline_root'], manifest)
        started = time.monotonic()
        final = measure(host, dataset, manifest['action_labels'],
                        {'gray': lambda row: tables['gray'],
                         'learned': lambda row: module.colors(row['id'])},
                        folder / 'final_measurements_v2', tables['gray'], candidates=True,
                        raw_generation=True, previews=True, deadline=time.monotonic() + 45 * 60)
        result = {'trial_id': folder.name, 'steps': args.steps, 'seed': args.seed, 'kind': args.kind,
                  'training_only': True, 'final': final, 'recovered_evaluator': True,
                  'wall_seconds_measurement': time.monotonic() - started,
                  'checkpoint_sha256': file_hash(checkpoint), 'parent_controls': metadata,
                  'decision': 'phase1_overfit_diagnostic_only'}
        atomic_json(folder / 'COMPLETED.json', result)
        append(args.root / 'experiments.jsonl', result)
        host.assert_frozen()
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
