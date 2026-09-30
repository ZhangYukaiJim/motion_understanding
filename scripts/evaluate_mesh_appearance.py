"""Matched gray/learned static mesh evaluation, isolated from the old reports."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data_preprocessing/scripts'))
from run_ntu_extensions import read_records, repair_incomplete_tail
from run_ntu_rgbd_demo import build_prompt, CONDITION_CONTEXT, summarize_benchmark
from run_penn_action_mesh_demo import _parse_response_object, parse_closed_set_label, _encode_webm
from motion_understanding.models.frozen_qwen_action import MESH_CONTEXT
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, gpu_lease, immutable_json, load_config


def strict_label(response, labels):
    payload = _parse_response_object(response)
    candidate = payload.get('label', response)
    if not isinstance(candidate, str):
        return None
    candidate = candidate.strip().casefold()
    return next((label for label in labels if label.casefold() == candidate), None)


def paired_subject_interval(gray, learned, repetitions=2000):
    left = {row['sequence_id']: row for row in gray}
    right = {row['sequence_id']: row for row in learned}
    if left.keys() != right.keys() or not left:
        raise ValueError('Paired statistics require identical nonempty evaluation IDs')
    groups = defaultdict(list)
    for name, row in left.items():
        groups[row['subject']].append(int(right[name]['correct']) - int(row['correct']))
    sums = np.array([sum(group) for group in groups.values()])
    sizes = np.array([len(group) for group in groups.values()])
    rng = np.random.default_rng(0)
    draws = rng.integers(len(groups), size=(repetitions, len(groups)))
    differences = sums[draws].sum(1) / sizes[draws].sum(1)
    return {'delta': float(sums.sum() / sizes.sum()), 'ci95': np.quantile(differences, [.025, .975]).tolist(),
            'method': 'paired primary-subject cluster bootstrap', 'subjects': len(groups), 'clips': len(left)}


def evaluate(config, checkpoint, split, profile, limit=0, evaluation_name=None):
    import torch
    from PIL import Image
    from motion_understanding.models.mesh_appearance import StaticMeshAppearance
    from motion_understanding.models.frozen_qwen_action import FrozenQwenAction
    from motion_understanding.rendering.fixed_mesh import render_colors
    root = Path(config['output_root'])
    path = Path(config['data']['test_manifest']) if split == 'test' else root / f'manifests/{split}.json'
    manifest = json.loads(path.read_text())
    rows = manifest['clips'][:limit] if limit else manifest['clips']
    labels = manifest['action_labels']
    checkpoint_hash = file_hash(checkpoint)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload['hyper_parameters']['config']['model'] != config['model']:
        raise ValueError('Evaluation backbone differs from training backbone')
    if split == 'test' and payload['hyper_parameters']['contract_id'] != json.loads((root / 'runs/pilot/COMPLETED.json').read_text())['contract_id']:
        raise ValueError('Official evaluation requires a completed pilot checkpoint')
    with np.load(root / 'topology.npz') as topology:
        appearance = StaticMeshAppearance(topology['vertices'], topology['faces'], **config['appearance']).cuda()
    appearance.load_state_dict({k.removeprefix('appearance.'): v for k, v in payload['state_dict'].items()}, strict=True)
    prompt = build_prompt(condition='mesh_only', action_labels=labels, fewshot=profile == 'fewshot', cot=False)
    prompt = prompt.replace(CONDITION_CONTEXT['mesh_only'], MESH_CONTEXT)
    host = FrozenQwenAction(config['model'])
    scope = evaluation_name or split
    if not scope.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Invalid evaluation scope name')
    experiment = root / 'benchmark' / checkpoint_hash[:12] / scope / profile
    contract = {'model': config['model'], 'checkpoint_sha256': checkpoint_hash, 'manifest_sha256': file_hash(path),
                'prompt': prompt, 'profile': profile, 'limit': limit, 'raster_sha256': file_hash(root / 'raster_contract.json'),
                'pixel_encoding': 'float32', 'max_new_tokens': 192, 'seed': config['seed']}
    if evaluation_name:
        contract['demo_subset'] = manifest['demo_subset']
    immutable_json(experiment / 'contract.json', contract)
    outputs = {}
    first_per_class = {}
    for row in rows:
        first_per_class.setdefault(row['action'], row.get('id', row.get('sequence_id')))
    for condition in ('gray', 'learned'):
        output = experiment / condition
        output.mkdir(parents=True, exist_ok=True)
        predictions = output / 'predictions.jsonl'
        contract_id = fingerprint({**contract, 'condition': condition})
        records = read_records(predictions, contract_id)
        repair_incomplete_tail(predictions)
        done = {row['sequence_id'] for row in records}
        expected = {row.get('id', row.get('sequence_id')) for row in rows}
        if not done <= expected:
            raise ValueError('Prediction IDs outside the selected evaluation set')
        for row in rows:
            name = row.get('id', row.get('sequence_id'))
            if name in done:
                continue
            with np.load(root / 'raster' / f'{name}.npz', allow_pickle=False) as cache:
                arrays = {key: torch.from_numpy(cache[key].copy()).cuda() for key in cache.files}
            with torch.no_grad():
                colors = appearance() if condition == 'learned' else appearance.gray.expand(len(appearance.coordinates), 3)
                images = render_colors(colors, arrays)
            started = time.monotonic()
            response = host.generate(images, prompt, max_new_tokens=192)
            prediction = strict_label(response, labels)
            record = {'sequence_id': name, 'action': row['action'], 'subject': row['subject'], 'condition': condition,
                'response': response, 'parsed_label': prediction, 'correct': prediction == row['action'],
                'legacy_parsed_label': parse_closed_set_label(response, action_labels=labels),
                'elapsed_seconds': time.monotonic() - started, 'contract_id': contract_id,
                'frame_indices': json.loads((root / 'raster' / f'{name}.json').read_text())['frame_indices']}
            if name in first_per_class.values():
                media = root / 'preview' / checkpoint_hash[:12] / condition / name
                media.mkdir(parents=True, exist_ok=True)
                pngs = []
                for i, image in enumerate(images):
                    png = media / f'{i:02d}.png'
                    Image.fromarray(image.permute(1, 2, 0).mul(255).round().byte().cpu().numpy()).save(png)
                    pngs.append(png)
                video = media / 'video.webm'
                _encode_webm(pngs, video, fps=3.0)
                record['video'] = str(video.relative_to(root))
            with predictions.open('a') as handle:
                handle.write(json.dumps(record) + '\n')
                handle.flush()
            records.append(record)
            atomic_json(output / 'status.json', {'state': 'running', 'completed': len(records), 'expected': len(rows)})
            print(f'Eval {split}/{profile}/{condition} {len(records)}/{len(rows)}', flush=True)
        outputs[condition] = records
        atomic_json(output / 'status.json', {'state': 'complete', 'completed': len(records), 'expected': len(rows)})
    summary = summarize_benchmark(outputs['gray'] + outputs['learned'], action_labels=labels, conditions=['gray', 'learned'])
    summary['split'] = f'{split}/{evaluation_name}' if evaluation_name else split
    summary['expected'] = len(rows)
    summary['complete'] = all(len(records) == len(rows) for records in outputs.values())
    summary['full_benchmark'] = not evaluation_name and not limit
    summary['paired'] = paired_subject_interval(outputs['gray'], outputs['learned'])
    summary['contract'] = contract
    atomic_json(experiment / 'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    parser.add_argument('--profile', choices=['direct', 'fewshot'], default='direct')
    parser.add_argument('--precision', choices=['bf16', 'nf4'])
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.precision:
        config['model']['precision'] = args.precision
    os.environ['CUDA_VISIBLE_DEVICES'] = str(config['physical_gpu'])
    with gpu_lease(config):
        evaluate(config, args.checkpoint, args.split, args.profile, args.limit)
