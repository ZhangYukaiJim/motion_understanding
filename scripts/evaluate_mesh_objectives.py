"""Matched Direct evaluation for controlled mesh-appearance objectives.

This evaluator is intentionally limited to the frozen train/validation manifests.
It compares Gray with explicitly supplied appearance checkpoints under one Qwen
process and one Direct prompt; it never evaluates the official test split.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from evaluate_mesh_appearance import strict_label
from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import ReadOnlyRasters, append, load_manifest, paired_changes, summarize
from run_mesh_appearance_demo import demo_gpu_lease


ROOT = Path(__file__).resolve().parents[1]


def parse_checkpoint_specs(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if '=' not in value:
            raise ValueError(f'Expected NAME=CHECKPOINT, got {value!r}')
        name, raw_path = value.split('=', 1)
        path = Path(raw_path).expanduser().resolve()
        if not name or name == 'gray' or name in result:
            raise ValueError(f'Invalid or duplicate objective name: {name!r}')
        if not path.is_file():
            raise FileNotFoundError(path)
        result[name] = path
    if not result:
        raise ValueError('At least one objective checkpoint is required')
    return result


def load_appearance(checkpoint: Path, vertices, faces, config):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = StaticMeshAppearance(vertices, faces, **config['appearance']).cuda()
    state = {key.removeprefix('appearance.'): value for key, value in payload['state_dict'].items()
             if key.startswith('appearance.')}
    if not state:
        raise ValueError(f'No appearance parameters in {checkpoint}')
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, payload


def evaluate(args):
    root = args.root.resolve()
    config = json.loads((root / 'config.json').read_text())
    manifest_path, manifest = load_manifest(root, args.split)
    checkpoints = parse_checkpoint_specs(args.checkpoint)
    baseline = Path(config['baseline_root'])
    with __import__('numpy').load(baseline / 'topology.npz') as topology:
        vertices, faces = topology['vertices'].copy(), topology['faces'].copy()

    suffix = f'_{args.evaluation_name}' if args.evaluation_name else ''
    output = root / 'phase4' / f'eval_{args.split}_direct{suffix}_v1'
    prompt = direct_prompt(manifest['action_labels'])
    provenance = code_provenance()
    signature = {
        'config': config,
        'split': args.split,
        'evaluation_name': args.evaluation_name,
        'manifest_sha256': file_hash(manifest_path),
        'prompt': prompt,
        'conditions': ['gray', *checkpoints],
        'checkpoints': {name: {'path': str(path), 'sha256': file_hash(path)}
                        for name, path in checkpoints.items()},
        'test_evaluation': False,
        'automatic_skeletonllm_resume': False,
        'source_sha256': provenance['source_sha256'],
    }
    immutable_json(output / 'contract.json', {
        'signature': signature,
        'command': shlex.join([sys.executable, *sys.argv]),
        'authorized_gpu': args.gpu,
    })

    dataset = ReadOnlyRasters(baseline, manifest, 'cuda:0')
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid):
        host = QwenCandidateAction(config['model'])
        appearances = {'gray': None}
        for name, path in checkpoints.items():
            appearances[name], _ = load_appearance(path, vertices, faces, config)

        started = time.monotonic()
        outputs = {}
        for condition, appearance in appearances.items():
            folder = output / condition
            prediction_path = folder / 'predictions.jsonl'
            rows = []
            if prediction_path.exists():
                lines = prediction_path.read_text().splitlines(keepends=True)
                if lines and not lines[-1].endswith('\n'):
                    raise ValueError(f'Incomplete prediction tail: {prediction_path}')
                rows = [json.loads(line) for line in lines]
                by_id = {record['id']: record for record in manifest['clips']}
                for row in rows:
                    expected = by_id.get(row.get('sequence_id'))
                    parsed = strict_label(row.get('response', ''), manifest['action_labels'])
                    if (expected is None or row.get('condition') != condition
                            or row.get('action') != expected['action']
                            or row.get('subject') != expected['subject']
                            or row.get('parsed_label') != parsed
                            or row.get('correct') != (parsed == expected['action'])):
                        raise ValueError(f'Resumed prediction metadata mismatch for {condition}')
            done = {row['sequence_id'] for row in rows}
            expected = {row['id'] for row in manifest['clips']}
            if not done <= expected or len(done) != len(rows):
                raise ValueError(f'Invalid resumed predictions for {condition}')
            for index, record in enumerate(manifest['clips']):
                if record['id'] in done:
                    continue
                cache = dataset[index]['cache']
                with torch.no_grad():
                    colors = (appearance() if appearance is not None
                              else torch.tensor(config['appearance']['gray'], device='cuda:0').expand(len(vertices), 3))
                    images = render_colors(colors, cache)
                generated_at = time.monotonic()
                response = host.generate(images, prompt, max_new_tokens=config['evaluation']['max_new_tokens'])
                parsed = strict_label(response, manifest['action_labels'])
                row = {'sequence_id': record['id'], 'action': record['action'], 'subject': record['subject'],
                       'condition': condition, 'response': response, 'parsed_label': parsed,
                       'correct': parsed == record['action'], 'seconds': time.monotonic() - generated_at}
                append(prediction_path, row)
                rows.append(row)
                atomic_json(folder / 'status.json', {'state': 'running', 'completed': len(rows),
                            'expected': len(manifest['clips'])})
                print(f'{args.split}/{condition}: {len(rows)}/{len(manifest["clips"])}', flush=True)
            outputs[condition] = rows
            atomic_json(folder / 'status.json', {'state': 'complete', 'completed': len(rows),
                        'expected': len(manifest['clips'])})

        summary = {'split': args.split, 'test_evaluation': False, 'complete': True,
                   'conditions': {name: summarize(rows, manifest['action_labels'])
                                 for name, rows in outputs.items()},
                   'paired_vs_gray': {name: paired_changes(outputs['gray'], rows, 'parsed_label')
                                      for name, rows in outputs.items() if name != 'gray'},
                   'wall_seconds': time.monotonic() - started,
                   'peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30,
                   'contract': signature}
        atomic_json(output / 'summary.json', summary)
        append(root / 'experiments.jsonl', {'trial_id': output.name, 'artifact_path': str(output),
               'decision': 'matched_direct_objective_comparison', **summary})
        host.assert_frozen()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--split', choices=['train_probe', 'val'], default='val')
    parser.add_argument('--checkpoint', action='append', required=True,
                        help='Objective checkpoint as NAME=/absolute/path/to/final.ckpt')
    parser.add_argument('--evaluation-name', default='',
                        help='Optional alphanumeric/underscore suffix for an independent frozen run')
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
