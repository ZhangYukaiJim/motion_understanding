"""Run one bounded Phase 1 tiny-set overfit control and evaluate it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import time

import numpy as np
import torch

from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule
from motion_understanding.models.qwen_candidate_action import CANDIDATE_FORMAT, QwenCandidateAction
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json, load_config
from evaluate_mesh_appearance import strict_label
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import ReadOnlyRasters, controls, load_manifest, paired_changes, summarize, train_diagnostic
from run_mesh_appearance_demo import demo_gpu_lease


def load_geometry(root):
    with np.load(Path(root) / 'topology.npz') as topology:
        return topology['vertices'].copy(), topology['faces'].copy()


def load_appearance(config, host, vertices, faces, kind, seed, steps, labels, clip_ids, folder):
    contract = json.loads((folder / 'contract.json').read_text())
    module = MeshOverfitModule(vertices, faces, host, labels, clip_ids, config, kind,
                               fingerprint(contract), folder)
    checkpoint = torch.load(folder / 'final.ckpt', map_location='cpu', weights_only=True)
    module.load_state_dict(checkpoint['state_dict'], strict=True)
    module.appearance.to(host.device)
    module.appearance.eval()
    return module


def evaluate(config, host, vertices, faces, kind, seed, steps, deadline):
    root = Path(config['output_root'])
    manifest_path, manifest = load_manifest(root, 'tiny')
    dataset = ReadOnlyRasters(config['baseline_root'], manifest, 'cuda:0')
    folder = root / 'phase1' / f'{kind}_seed{seed}_steps{steps}'
    evaluation = folder / 'evaluation_json_v1'
    contract = {
        'config': config, 'kind': kind, 'seed': seed, 'steps': steps,
        'manifest_sha256': file_hash(manifest_path), 'candidate_format': CANDIDATE_FORMAT,
        'prompt': direct_prompt(manifest['action_labels']), 'provenance': code_provenance(),
        'command': shlex.join(__import__('sys').argv), 'training_only': True,
    }
    contract_path = evaluation / 'contract.json'
    if contract_path.exists():
        existing = json.loads(contract_path.read_text())
        for key in ('kind', 'seed', 'steps', 'manifest_sha256', 'candidate_format', 'prompt'):
            if existing.get(key) != contract[key]:
                raise ValueError(f'Phase 1 evaluation contract mismatch: {key}')
    else:
        immutable_json(contract_path, contract)
    module = load_appearance(config, host, vertices, faces, kind, seed, steps, manifest['action_labels'],
                             [row['id'] for row in manifest['clips']], folder)
    gray = torch.tensor(config['appearance']['gray'], device=host.device).expand(len(vertices), 3)
    conditions = {'gray': lambda row: gray, 'learned': lambda row: module.colors(row['id'])}
    outputs = {}
    prompt = direct_prompt(manifest['action_labels'])
    for condition, provider in conditions.items():
        path = evaluation / condition / 'predictions.jsonl'
        records = []
        if path.exists():
            records = [json.loads(line) for line in path.read_text().splitlines()]
        done = {row['sequence_id'] for row in records}
        for index, row in enumerate(dataset.records):
            if time.monotonic() >= deadline:
                raise TimeoutError('Phase 1 evaluation wall-time cap reached')
            if row['id'] in done:
                continue
            batch = dataset[index]
            with torch.no_grad():
                images = render_colors(provider(row), batch['cache'])
            started = time.monotonic()
            response = host.generate(images, prompt, max_new_tokens=config['evaluation']['max_new_tokens'])
            parsed = strict_label(response, manifest['action_labels'])
            score = host.score_candidates(images, prompt, manifest['action_labels'])
            record = {'sequence_id': row['id'], 'action': row['action'], 'subject': row['subject'],
                      'condition': condition, 'response': response, 'parsed_label': parsed,
                      'correct': parsed == row['action'], 'candidate_prediction': score['prediction'],
                      'candidate': score, 'seconds': time.monotonic() - started}
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a') as handle:
                handle.write(json.dumps(record) + '\n')
            records.append(record)
            atomic_json(evaluation / condition / 'status.json', {'state': 'running',
                        'completed': len(records), 'expected': len(dataset)})
            print(f'{kind}/seed{seed}/{condition}: {len(records)}/{len(dataset)}', flush=True)
        outputs[condition] = records
        atomic_json(evaluation / condition / 'status.json', {'state': 'complete',
                    'completed': len(records), 'expected': len(dataset)})
    summary = {'trial_id': f'{kind}_seed{seed}_steps{steps}_evaluation_json_v1', 'split': 'train',
               'diagnostic_only': True, 'conditions': {key: summarize(value, manifest['action_labels'])
                                                       for key, value in outputs.items()},
               'paired_vs_gray': {key: {p: paired_changes(outputs['gray'], value, p)
                                         for p in ('parsed_label', 'candidate_prediction')}
                                  for key, value in outputs.items() if key != 'gray'},
               'complete': True, 'candidate_format': CANDIDATE_FORMAT,
               'decision': 'phase1_overfit_diagnostic_only'}
    atomic_json(evaluation / 'summary.json', summary)
    with (root / 'experiments.jsonl').open('a') as handle:
        handle.write(json.dumps({**summary, 'artifact_path': str(evaluation)}) + '\n')
    host.assert_frozen()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1/config.json'))
    parser.add_argument('--kind', choices=['per_clip', 'shared'], required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--wall-minutes', type=float, default=45)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    config = load_config(args.config)
    config = {**config, 'physical_gpu': args.gpu}
    os_env = {'CUDA_VISIBLE_DEVICES': str(args.gpu), 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
    import os
    os.environ.update(os_env)
    deadline = time.monotonic() + args.wall_minutes * 60
    with demo_gpu_lease(config, args.allow_gpu_pid):
        colors, _, vertices, faces = controls(config)
        host = QwenCandidateAction(config['model'])
        train_diagnostic(config, host, vertices, faces, args.kind, args.steps, args.seed, deadline,
                         code_provenance(), decision='phase1_training_complete_pending_evaluation')
        result = evaluate(config, host, vertices, faces, args.kind, args.seed, args.steps, deadline)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
