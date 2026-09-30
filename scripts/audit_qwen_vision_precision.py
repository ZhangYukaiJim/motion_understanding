"""Audit the Qwen vision tower alone, excluding the language decoder."""
from contextlib import nullcontext
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from motion_understanding.models.frozen_qwen_action import FrozenQwenAction
from motion_understanding.models.qwen_candidate_action import evaluation_checkpoint_state
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import ReadOnlyRasters, controls, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease


def vision_loss(vision, pixel_values, grid_thw):
    output = vision(pixel_values, grid_thw=grid_thw, return_dict=True)
    return output.pooler_output.float().square().mean()


def audit(host, pixel_values, grid_thw, checkpoint_training, dtype):
    source = pixel_values.detach().clone().to(dtype).requires_grad_(True)
    mode = nullcontext() if checkpoint_training else evaluation_checkpoint_state(host.checkpoint_layers)
    with mode, torch.enable_grad():
        value = vision_loss(host.model.model.visual, source, grid_thw)
        gradient, = torch.autograd.grad(value, source)
    if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
        raise RuntimeError('Missing or nonfinite vision-tower gradient')
    direction = gradient / gradient.abs().max()
    expected = float((gradient.float() * direction.float()).sum())
    rows = []
    mode = nullcontext() if checkpoint_training else evaluation_checkpoint_state(host.checkpoint_layers)
    with mode, torch.no_grad():
        for epsilon in (.002, .01, .05, .1):
            high = vision_loss(host.model.model.visual, source + epsilon * direction, grid_thw)
            low = vision_loss(host.model.model.visual, source - epsilon * direction, grid_thw)
            finite_difference = float((high - low) / (2 * epsilon))
            rows.append({'epsilon': epsilon, 'loss_plus': float(high), 'loss_minus': float(low),
                         'finite_difference': finite_difference, 'autograd_derivative': expected,
                         'relative_error': abs(finite_difference - expected) / max(abs(expected), 1e-12)})
    return {'source_dtype': str(source.dtype), 'loss': float(value.detach()),
            'gradient_norm': float(gradient.float().norm()), 'gradient_max': float(gradient.float().abs().max()),
            'checkpoint_layers_training': checkpoint_training, 'probes': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--frames', type=int, default=2)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    root = args.root
    folder = root / 'audits/qwen_vision_precision_v1'
    if (folder / 'result.json').exists():
        raise RuntimeError('Audit already exists; use a new version for another run')
    config = json.loads((root / 'config.json').read_text())
    manifest_path, manifest = load_manifest(root, 'tiny')
    immutable_json(folder / 'contract.json', {'config': config, 'manifest_sha256': file_hash(manifest_path),
        'clip_id': manifest['clips'][0]['id'], 'gpu': args.gpu, 'frames': args.frames,
        'provenance': code_provenance(), 'command': shlex.join([sys.executable, *sys.argv]),
        'scope': 'Qwen vision tower only; train-only', 'dtypes': ['torch.float32', 'torch.bfloat16']})
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid):
        colors, _, _, _ = controls(config)
        host = FrozenQwenAction(config['model'])
        batch = ReadOnlyRasters(config['baseline_root'], manifest, 'cuda:0')[0]
        images = render_colors(colors['gray'], batch['cache'])[:args.frames]
        prefix = host.inputs(images, 'vision tower diagnostic')
        started = time.monotonic()
        result = {'sequence_id': batch['record']['id'], 'frames': args.frames, 'results': {}, 'wall_seconds': None}
        for name, dtype in [('float32_source', torch.float32), ('bfloat16_source', torch.bfloat16)]:
            for checkpoint_training in (True, False):
                key = f'checkpoint_training_{str(checkpoint_training).lower()}'
                result['results'][f'{name}/{key}'] = audit(host, prefix['pixel_values'],
                                                            prefix['image_grid_thw'], checkpoint_training, dtype)
        host.assert_frozen()
        result['wall_seconds'] = time.monotonic() - started
        atomic_json(folder / 'result.json', result)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
