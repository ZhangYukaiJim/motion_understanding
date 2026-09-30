"""Run the predeclared candidate-likelihood diagnostic on train/validation clips.

This is an auxiliary evaluation only. It uses one deterministic clip per seen
action class, compares Gray with supplied static-appearance checkpoints, and
never touches the official test manifest.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from evaluate_mesh_objectives import load_appearance, parse_checkpoint_specs
from motion_understanding.models.qwen_candidate_action import CANDIDATE_FORMAT, QwenCandidateAction
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import ReadOnlyRasters, append, load_manifest, paired_changes, summarize
from run_mesh_appearance_demo import demo_gpu_lease


def one_per_class(root: Path, split: str):
    source_path, source = load_manifest(root, split)
    rows = []
    for label in source['action_labels']:
        candidates = sorted((row for row in source['clips'] if row['action'] == label),
                            key=lambda row: row['id'])
        if not candidates:
            raise ValueError(f'No clips available for {label!r}')
        rows.append(candidates[0])
    manifest = {**source, 'clips': rows, 'selected_from': str(source_path),
                'selected_from_sha256': file_hash(source_path),
                'selection': 'lexicographically first clip per action class',
                'purpose': 'fixed candidate-likelihood diagnostic; no model selection'}
    return source_path, source, manifest


def evaluate(args):
    root = args.root.resolve()
    config = json.loads((root / 'config.json').read_text())
    source_path, source, manifest = one_per_class(root, args.split)
    selected_path = root / 'manifests' / f'candidate_{args.split}_one_per_class_v1.json'
    immutable_json(selected_path, manifest)
    manifest = json.loads(selected_path.read_text())
    checkpoints = parse_checkpoint_specs(args.checkpoint)
    with np.load(Path(config['baseline_root']) / 'topology.npz') as topology:
        vertices, faces = topology['vertices'].copy(), topology['faces'].copy()

    suffix = f'_{args.evaluation_name}' if args.evaluation_name else ''
    output = root / 'phase4' / f'candidate_{args.split}_one_per_class{suffix}_v1'
    prompt = direct_prompt(manifest['action_labels'])
    signature = {
        'config': config,
        'split': args.split,
        'source_manifest_sha256': file_hash(source_path),
        'selected_manifest_sha256': file_hash(selected_path),
        'prompt': prompt,
        'candidate_format': CANDIDATE_FORMAT,
        'conditions': ['gray', *checkpoints],
        'checkpoints': {name: {'path': str(path), 'sha256': file_hash(path)}
                        for name, path in checkpoints.items()},
        'official_test_used': False,
        'automatic_skeletonllm_resume': False,
        'source_sha256': code_provenance()['source_sha256'],
    }
    immutable_json(output / 'contract.json', {
        'signature': signature,
        'command': shlex.join([sys.executable, *sys.argv]),
        'authorized_gpu': args.gpu,
    })

    dataset = ReadOnlyRasters(config['baseline_root'], manifest, 'cuda:0')
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid):
        host = QwenCandidateAction(config['model'])
        appearances = {'gray': None}
        for name, path in checkpoints.items():
            appearances[name], _ = load_appearance(path, vertices, faces, config)

        gray = torch.tensor(config['appearance']['gray'], device='cuda:0').expand(len(vertices), 3)
        outputs = {}
        started = time.monotonic()
        for condition, appearance in appearances.items():
            folder = output / condition
            path = folder / 'predictions.jsonl'
            rows = []
            if path.exists():
                lines = path.read_text().splitlines(keepends=True)
                if lines and not lines[-1].endswith('\n'):
                    raise ValueError(f'Incomplete prediction tail: {path}')
                rows = [json.loads(line) for line in lines]
            expected = {row['id']: row for row in manifest['clips']}
            for row in rows:
                source = expected.get(row.get('sequence_id'))
                score = row.get('candidate')
                if (source is None or row.get('action') != source['action']
                        or row.get('subject') != source['subject']
                        or row.get('condition') != condition or not isinstance(score, dict)
                        or row.get('candidate_prediction') != score.get('prediction')
                        or row.get('candidate_correct') != (score.get('prediction') == source['action'])):
                    raise ValueError(f'Resumed candidate metadata mismatch for {condition}')
            done = {row['sequence_id'] for row in rows}
            if len(done) != len(rows):
                raise ValueError(f'Duplicate resumed candidate rows for {condition}')
            for index, record in enumerate(manifest['clips']):
                if record['id'] in done:
                    continue
                cache = dataset[index]['cache']
                with torch.no_grad():
                    colors = gray if appearance is None else appearance()
                    images = render_colors(colors, cache)
                scored_at = time.monotonic()
                score = host.score_candidates(images, prompt, manifest['action_labels'])
                row = {
                    'sequence_id': record['id'],
                    'action': record['action'],
                    'subject': record['subject'],
                    'condition': condition,
                    'candidate_prediction': score['prediction'],
                    'candidate_correct': score['prediction'] == record['action'],
                    'candidate_margin': score['margin'],
                    'candidate': score,
                    'seconds': time.monotonic() - scored_at,
                }
                append(path, row)
                rows.append(row)
                atomic_json(folder / 'status.json', {
                    'state': 'running', 'completed': len(rows),
                    'expected': len(manifest['clips']),
                })
                print(f'{args.split}/{condition}: {len(rows)}/{len(manifest["clips"])}', flush=True)
            outputs[condition] = rows
            atomic_json(folder / 'status.json', {
                'state': 'complete', 'completed': len(rows),
                'expected': len(manifest['clips']),
            })

        summary = {
            'split': args.split,
            'clips': len(manifest['clips']),
            'classes': len(manifest['action_labels']),
            'candidate_format': CANDIDATE_FORMAT,
            'conditions': {name: summarize(rows, manifest['action_labels'])
                           for name, rows in outputs.items()},
            'paired_vs_gray': {
                name: paired_changes(outputs['gray'], rows, 'candidate_prediction')
                for name, rows in outputs.items() if name != 'gray'
            },
            'wall_seconds': time.monotonic() - started,
            'official_test_used': False,
            'complete': True,
            'contract': signature,
        }
        atomic_json(output / 'summary.json', summary)
        append(root / 'experiments.jsonl', {
            'trial_id': output.name,
            'artifact_path': str(output),
            'decision': 'auxiliary_candidate_likelihood_diagnostic_only',
            **summary,
        })
        host.assert_frozen()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--split', choices=['train_probe', 'val'], default='val')
    parser.add_argument('--checkpoint', action='append', required=True,
                        help='Condition checkpoint as NAME=/absolute/path/to/final.ckpt')
    parser.add_argument('--evaluation-name', default='',
                        help='Optional safe suffix for an immutable independent run')
    parser.add_argument('--gpu', type=int, choices=[0, 1], required=True)
    parser.add_argument('--allow-gpu-pid', action='append', type=int, default=[])
    args = parser.parse_args()
    if args.evaluation_name and not args.evaluation_name.replace('_', '').isalnum():
        parser.error('Evaluation name must contain only letters, numbers, and underscores')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    evaluate(args)


if __name__ == '__main__':
    main()
