"""Verify completed Phase 1 checkpoints under the full 48-label action space."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from mesh_phase1_measurements import measure
from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule
from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.models.frozen_qwen_action import action_prompt
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import ReadOnlyRasters, append, controls, load_manifest, paired_changes
from run_mesh_appearance_demo import demo_gpu_lease


TRIALS = (
    ('per_clip', 0, 200, 'per_clip_seed0_steps200'),
    ('shared', 0, 200, 'shared_seed0_steps200'),
    ('per_clip', 1, 200, 'per_clip_seed1_steps200_curves_v2'),
)


def verification_manifest(full_manifest, tiny_manifest):
    full_ids = {row['id'] for row in full_manifest['clips']}
    if not set(tiny_manifest['action_labels']) <= set(full_manifest['action_labels']):
        raise ValueError('Tiny labels must be a subset of the full 48-label space')
    if not set(row['id'] for row in tiny_manifest['clips']) <= full_ids:
        raise ValueError('Tiny verification clips must come from the frozen train manifest')
    return {'action_labels': list(full_manifest['action_labels']), 'clips': list(tiny_manifest['clips']),
            'split': 'train', 'official_test_used': False, 'training_only': True,
            'purpose': 'Phase 1 full-label verification on the frozen tiny clip IDs',
            'source_manifest_sha256': full_manifest.get('_source_sha256'),
            'tiny_manifest_sha256': tiny_manifest.get('_source_sha256')}


def verified_checkpoint(root, tiny, kind, seed, steps, trial):
    folder = root / 'phase1' / trial
    checkpoint = folder / 'final.ckpt'
    contract = json.loads((folder / 'contract.json').read_text())
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    hparams = payload['hyper_parameters']
    if (hparams['clip_ids'] != [row['id'] for row in tiny['clips']]
            or hparams['labels'] != tiny['action_labels']):
        raise ValueError('Checkpoint clip order/labels must match the frozen training fixture')
    if (payload.get('global_step') != steps or hparams['kind'] != kind
            or contract['kind'] != kind or contract['seed'] != seed or contract['steps'] != steps
            or hparams['contract_id'] != fingerprint(contract)):
        raise ValueError(f'Checkpoint training contract mismatch for {trial}')
    digest = file_hash(checkpoint)
    if json.loads((folder/'COMPLETED.json').read_text())['checkpoint_sha256'] != digest:
        raise ValueError('Checkpoint no longer matches its completed training record')
    return payload, {'checkpoint_sha256': digest, 'training_contract_sha256': file_hash(folder/'contract.json'),
                     'kind': kind, 'seed': seed, 'steps': steps, 'clip_ids': hparams['clip_ids'],
                     'training_labels': hparams['labels']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, choices=[1], required=True)
    parser.add_argument('--allow-gpu-pid', action='append', type=int, default=[])
    parser.add_argument('--wall-minutes', type=float, default=60)
    parser.add_argument('--profile', choices=['full48', 'matched8'], default='full48')
    parser.add_argument('--candidates', action='store_true', help='Expensive JSON and raw-label likelihood auxiliaries')
    args = parser.parse_args()
    if not 0 < args.wall_minutes <= 120:
        parser.error('Full-label Phase 1 verification is capped at two hours')
    os.environ.update({'CUDA_VISIBLE_DEVICES': str(args.gpu), 'OMP_NUM_THREADS': '4',
                       'MKL_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false'})
    torch.set_num_threads(4)
    root = args.root
    raw_config = json.loads((root / 'config.json').read_text())
    full_path, full = load_manifest(root, 'train_probe')
    tiny_path, tiny = load_manifest(root, 'tiny')
    full = {**full, '_source_sha256': file_hash(full_path)}
    tiny = {**tiny, '_source_sha256': file_hash(tiny_path)}
    manifest = verification_manifest(full, tiny) if args.profile == 'full48' else {
        **tiny, 'training_only': True, 'purpose': 'Matched original eight-label training-loss diagnostics'}
    manifest_path = root / 'manifests' / f'phase1_{args.profile}_v1.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Existing full-label verification manifest changed')
    if not manifest_path.exists():
        immutable_json(manifest_path, manifest)
    folder = root / 'phase1' / f'{args.profile}_v1'
    checkpoints = {trial: verified_checkpoint(root, tiny, kind, seed, steps, trial)
                   for kind, seed, steps, trial in TRIALS}
    provenance = code_provenance()
    sources = ['scripts/evaluate_mesh_phase1_full48.py', 'scripts/mesh_phase1_measurements.py',
               'scripts/run_mesh_accuracy.py', 'scripts/prepare_mesh_accuracy.py',
               'scripts/evaluate_mesh_appearance.py', 'data_preprocessing/scripts/run_ntu_rgbd_demo.py',
               'src/motion_understanding/lightning/mesh_overfit_module.py',
               'src/motion_understanding/models/diagnostic_mesh_colors.py',
               'src/motion_understanding/models/mesh_appearance.py',
               'src/motion_understanding/models/frozen_qwen_action.py',
               'src/motion_understanding/models/qwen_candidate_action.py',
               'src/motion_understanding/rendering/fixed_mesh.py',
               'src/motion_understanding/utils/mesh_experiment.py']
    signature = {'config': raw_config, 'manifest_sha256': file_hash(manifest_path),
                'full_source_sha256': file_hash(full_path), 'tiny_source_sha256': file_hash(tiny_path),
                'labels': len(manifest['action_labels']), 'clips': len(manifest['clips']),
                'candidate_format': 'json_label_evidence_v1', 'prompt': direct_prompt(manifest['action_labels']),
                'raw_prompt': action_prompt(manifest['action_labels']), 'candidate_scores': args.candidates,
                'checkpoints': {trial: metadata for trial, (_, metadata) in checkpoints.items()},
                'controls': {key: file_hash(raw_config[key]) for key in ('selected_checkpoint', 'final_checkpoint')},
                'source_sha256': {key: provenance['source_sha256'][key] for key in sources}}
    contract = {'signature': signature, 'provenance': provenance,
                'command': shlex.join([sys.executable, *sys.argv]), 'training_only': True,
                'test_evaluation': False, 'automatic_skeletonllm_resume': False, 'authorized_gpu': args.gpu}
    contract_path = folder / 'contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text())['signature'] != signature:
        raise ValueError('Full-label verification contract changed; use a new version')
    if not contract_path.exists():
        immutable_json(contract_path, contract)
    if (folder/'summary.json').exists():
        print('Already complete:', folder)
        return
    config = {**raw_config, 'physical_gpu': args.gpu}
    started = time.monotonic()
    deadline = started + args.wall_minutes * 60
    with demo_gpu_lease(config, args.allow_gpu_pid):
        tables, metadata, vertices, faces = controls(config)
        host = QwenCandidateAction(config['model'])
        dataset = ReadOnlyRasters(config['baseline_root'], manifest, host.device)
        providers = {name: lambda row, value=value: value for name, value in tables.items()}
        for trial, (payload, _) in checkpoints.items():
            hp = payload['hyper_parameters']
            module = MeshOverfitModule(vertices, faces, host, hp['labels'], hp['clip_ids'], hp['config'],
                                      hp['kind'], hp['contract_id'], root/'phase1'/trial)
            module.load_state_dict(payload['state_dict'], strict=True)
            module.appearance.to(host.device).eval()
            providers[trial] = lambda row, model=module: model.colors(row['id'])
        results = {}
        torch.cuda.reset_peak_memory_stats()
        for condition, provider in providers.items():
            if time.monotonic() >= deadline:
                raise TimeoutError('Full-label verification wall-time cap reached')
            output = folder / condition
            if (output / 'summary.json').exists():
                results[condition] = json.loads((output / 'summary.json').read_text())
                continue
            if output.exists() and list(output.rglob('predictions.jsonl')):
                raise RuntimeError('Partial condition measurement: preserve it and use a new trial version')
            gray = tables['gray'].to(host.device)
            result = measure(host, dataset, manifest['action_labels'],
                             {condition: provider}, output, gray, candidates=args.candidates, raw_generation=True,
                             deadline=deadline, previews=False)
            result.update({'condition': condition, 'training_only': True,
                           'full_label_count': len(manifest['action_labels']), 'clip_count': len(manifest['clips']),
                           'parent_controls': metadata})
            atomic_json(output / 'summary.json', result)
            results[condition] = result
            print(f'{args.profile}/{condition}: {result["conditions"][condition]["free_generation"]}', flush=True)
            append(root / 'experiments.jsonl', {'trial_id': f'phase1_{args.profile}_{condition}',
                   'artifact_path': str(output), 'conditions': result['conditions'],
                   'decision': 'full_label_verification_diagnostic_only'})
        host.assert_frozen()
        peak = torch.cuda.max_memory_allocated()/2**30
    records = {condition: [json.loads(line) for line in
                (folder/condition/condition/'predictions.jsonl').read_text().splitlines()]
               for condition in results}
    summary = {'complete': True, 'training_only': True, 'clips': len(manifest['clips']),
               'classes': len(manifest['action_labels']), 'conditions': {
                   condition: result['conditions'][condition] for condition, result in results.items()},
               'paired_vs_gray': {condition: paired_changes(records['gray'], rows, 'parsed_label')
                                  for condition, rows in records.items() if condition != 'gray'},
               'profile': args.profile, 'peak_memory_gib': peak, 'candidate_scores': args.candidates,
               'wall_seconds': time.monotonic() - started, 'test_evaluation': False,
               'automatic_skeletonllm_resume': False}
    atomic_json(folder / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
