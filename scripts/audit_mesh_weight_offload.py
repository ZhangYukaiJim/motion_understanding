"""Validate identical inference with BF16 embedding/head weights held on CPU."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from evaluate_mesh_appearance import strict_label
from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import ReadOnlyRasters, append, controls, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    config = json.loads((args.root / 'config.json').read_text())
    settings = {**config['model'], 'checkpoint_activations': False, 'inference_weight_offload': True,
                'inference_offload_layers': 4, 'experimental_offload_audit': True}
    folder = args.root / 'audits/qwen_weight_offload_v2'
    if folder.exists():
        raise RuntimeError('Use a new version; preserve prior offload audit')
    manifest_path, manifest = load_manifest(args.root, 'pilot20')
    reference_path = args.root / 'phase0/pilot20/gray/predictions.jsonl'
    reference = {r['sequence_id']: r for r in map(json.loads, reference_path.read_text().splitlines())}
    immutable_json(folder / 'contract.json', {'config': config, 'model': settings,
        'manifest_sha256': file_hash(manifest_path), 'reference_sha256': file_hash(reference_path),
        'provenance': code_provenance(), 'command': shlex.join([sys.executable, *sys.argv]),
        'gpu': args.gpu, 'memory_fraction': .70,
        'expected_execution': 'Accelerate offload hooks move CPU embedding/head weights to GPU for each forward',
        'training': False, 'prompt': direct_prompt(manifest['action_labels'])})
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid, minimum_free_gib=17.5):
        torch.cuda.set_per_process_memory_fraction(.70)
        torch.cuda.reset_peak_memory_stats()
        tables, _, _, _ = controls(config)
        host = QwenCandidateAction(settings)
        dataset = ReadOnlyRasters(config['baseline_root'], manifest, 'cuda:0')
        rows = []
        started = time.monotonic()
        for batch in dataset:
            row = batch['record']
            images = render_colors(tables['gray'], batch['cache'])
            begin = time.monotonic()
            response = host.generate(images, direct_prompt(manifest['action_labels']), max_new_tokens=192)
            parsed = strict_label(response, manifest['action_labels'])
            old = reference[row['id']]
            result = {'id': row['id'], 'response': response, 'parsed_label': parsed,
                      'same_label': parsed == old['parsed_label'], 'same_text': response == old['response'],
                      'seconds': time.monotonic()-begin}
            rows.append(result)
            append(folder / 'predictions.jsonl', result)
            print(f'Offload parity: {len(rows)}/20 label={result["same_label"]} text={result["same_text"]}', flush=True)
        result = {'same_labels': sum(r['same_label'] for r in rows), 'same_texts': sum(r['same_text'] for r in rows),
                  'clips': len(rows), 'passed': all(r['same_label'] and r['same_text'] for r in rows),
                  'seconds_per_clip': (time.monotonic()-started)/len(rows),
                  'peak_memory_gib': torch.cuda.max_memory_allocated()/2**30,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved()/2**30,
                  'hf_device_map': host.model.hf_device_map, 'training_only': True}
        atomic_json(folder / 'result.json', result)
        print(json.dumps(result, indent=2))
        if not result['passed']:
            raise RuntimeError('Offload inference does not exactly reproduce the fixed reference')


if __name__ == '__main__':
    main()
