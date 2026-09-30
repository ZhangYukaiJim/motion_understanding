"""Evaluate bounded handcrafted frame-wise appearance encodings."""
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

from evaluate_mesh_appearance import strict_label
from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.rendering.dynamic_mesh import render_temporal_colors, temporal_static_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import ReadOnlyRasters, append, controls, load_manifest, paired_changes, summarize
from run_mesh_appearance_demo import demo_gpu_lease


VARIANTS = ('anatomical_bands', 'left_right', 'temporal_hue')


def load_timestamps(root: Path, clip_id: str) -> np.ndarray:
    clip = json.loads((root / 'poses' / clip_id / 'clip.json').read_text())
    timestamps = np.asarray([frame['timestamp'] for frame in clip['frames']], dtype=np.float32)
    if not len(timestamps) or not np.isfinite(timestamps).all() or (np.diff(timestamps) < 0).any():
        raise ValueError('Expected finite nondecreasing timestamps')
    return timestamps


def palettes(vertices: np.ndarray, timestamps: np.ndarray, gray: torch.Tensor) -> dict[str, torch.Tensor]:
    coordinates = torch.as_tensor(vertices, dtype=gray.dtype, device=gray.device)
    if len(timestamps) < 1 or not np.isfinite(timestamps).all() or (np.diff(timestamps) < 0).any():
        raise ValueError('Expected finite nondecreasing timestamps')
    if gray.shape != coordinates.shape:
        raise ValueError('Gray table and topology must have matching [V,3] shapes')
    y = (coordinates[:, 1] - coordinates[:, 1].min()) / max(float(coordinates[:, 1].max() - coordinates[:, 1].min()), 1e-6)
    x = coordinates[:, 0]
    anatomical = gray.clone()
    bands = [
        (y > .88, torch.tensor([.90, .35, .18])),
        ((y > .62) & (y <= .88) & (x.abs() <= .34), torch.tensor([.20, .62, .92])),
        ((y > .42) & (y <= .88) & (x.abs() > .34), torch.tensor([.95, .66, .16])),
        ((y <= .42) & (x < 0), torch.tensor([.42, .80, .38])),
        ((y <= .42) & (x >= 0), torch.tensor([.78, .38, .78])),
    ]
    for mask, color in bands:
        anatomical[mask] = color.to(gray)
    left_right = gray.expand(len(vertices), 3).clone()
    left_right[x < -.04] = gray.new_tensor([.25, .58, .92])
    left_right[x > .04] = gray.new_tensor([.94, .34, .22])
    elapsed = timestamps - timestamps[0]
    times = torch.as_tensor(elapsed / max(float(elapsed[-1]), 1e-6), device=gray.device)
    start, end = gray.new_tensor([.12, .62, .96]), gray.new_tensor([.96, .31, .10])
    temporal = start[None, None, :] * (1 - times[:, None, None]) + end[None, None, :] * times[:, None, None]
    temporal = temporal.expand(-1, len(vertices), -1).clone()
    return {'anatomical_bands': anatomical.unsqueeze(0).expand(len(times), -1, -1),
            'left_right': left_right.unsqueeze(0).expand(len(times), -1, -1),
            'temporal_hue': temporal}


def evaluate(args):
    root = args.root
    config = json.loads((root / 'config.json').read_text())
    manifest_path, manifest = load_manifest(root, args.split)
    folder = root / 'phase2' / f'handcrafted_{args.split}_v1'
    if folder.exists():
        raise RuntimeError(f'Preserve existing Phase 2 output: {folder}')
    metadata_paths = [Path(config['baseline_root']) / 'poses' / row['id'] / 'clip.json' for row in manifest['clips']]
    timestamps = {row['id']: load_timestamps(Path(config['baseline_root']), row['id']) for row in manifest['clips']}
    immutable_json(folder / 'contract.json', {
        'config': config, 'manifest_sha256': file_hash(manifest_path),
        'split': manifest['split'], 'variants': ['gray', 'static100', 'static1000', *VARIANTS],
        'metadata_hashes': {str(p): file_hash(p) for p in metadata_paths},
        'dynamic_renderer': 'temporal_local_vertex_v1',
        'person_identity': 'all variants share colors between people; no speed or per-person inputs',
        'anatomical_mapping': 'approximate canonical coordinate bands',
        'temporal_encoding': 'elapsed sampled timestamp / total duration; duplicate times receive equal colors',
        'prompt': direct_prompt(manifest['action_labels']), 'command': shlex.join([sys.executable, *sys.argv]),
        'provenance': code_provenance(), 'training_only': manifest['split'] == 'train',
        'official_test_used': False, 'authorized_gpu': args.gpu, 'wall_minutes': args.wall_minutes,
        'control_checkpoint_sha256': {k: file_hash(config[k]) for k in ('selected_checkpoint', 'final_checkpoint')}})
    os_env = {'CUDA_VISIBLE_DEVICES': str(args.gpu), 'TOKENIZERS_PARALLELISM': 'false'}
    os.environ.update(os_env)
    torch.set_num_threads(4)
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid):
        tables, metadata, topology, _ = controls(config)
        gray = tables['gray'].to('cuda:0')
        host = QwenCandidateAction(config['model'])
        dataset = ReadOnlyRasters(config['baseline_root'], manifest, 'cuda:0')
        prompt = direct_prompt(manifest['action_labels'])
        outputs = {}
        started = time.monotonic()
        deadline = started + args.wall_minutes * 60
        conditions = ['gray', 'static100', 'static1000', *VARIANTS]
        for condition in conditions:
            records = []
            for index, row in enumerate(manifest['clips']):
                batch = dataset[index]
                if time.monotonic() >= deadline:
                    raise TimeoutError('Handcrafted evaluation time budget exhausted')
                if condition in tables:
                    images = render_temporal_colors(temporal_static_colors(tables[condition], int(batch['cache']['shape'][0])), batch['cache'])
                else:
                    frame_colors = palettes(topology, timestamps[row['id']], gray)[condition]
                    images = render_temporal_colors(frame_colors, batch['cache'])
                response = host.generate(images, prompt, max_new_tokens=config['evaluation']['max_new_tokens'])
                parsed = strict_label(response, manifest['action_labels'])
                records.append({'sequence_id': row['id'], 'action': row['action'], 'subject': row['subject'],
                                'condition': condition, 'response': response, 'parsed_label': parsed,
                                'correct': parsed == row['action']})
                append(folder / condition / 'predictions.jsonl', records[-1])
                atomic_json(folder / condition / 'status.json', {'state': 'running', 'completed': len(records)})
                print(f'{args.split}/{condition}: {index + 1}/{len(dataset)}', flush=True)
            outputs[condition] = records
            atomic_json(folder / condition / 'status.json', {'state': 'complete', 'completed': len(records)})
        summary = {'trial_id': folder.name, 'split': manifest['split'], 'conditions': {
            key: summarize(value, manifest['action_labels']) for key, value in outputs.items()},
            'paired_vs_gray': {key: paired_changes(outputs['gray'], value, 'parsed_label')
                               for key, value in outputs.items() if key != 'gray'},
            'control_metadata': metadata, 'wall_seconds': time.monotonic() - started,
            'dynamic_renderer': 'temporal_local_vertex_v1', 'complete': True}
        atomic_json(folder / 'summary.json', summary)
        append(root / 'experiments.jsonl', {**summary, 'artifact_path': str(folder),
               'decision': 'phase2_handcrafted_first_pass'})
        host.assert_frozen()
        print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--split', choices=['pilot20', 'train_probe', 'val'], default='pilot20')
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', action='append', type=int, default=[])
    parser.add_argument('--wall-minutes', type=float, default=45)
    args = parser.parse_args()
    if not 0 < args.wall_minutes <= 90:
        parser.error('Each handcrafted trial must be capped at 90 minutes or less')
    evaluate(args)


if __name__ == '__main__':
    main()
