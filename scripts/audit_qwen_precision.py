"""Audit the frozen Qwen model loss after the image processor, on one train-only clip."""
from contextlib import nullcontext
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from motion_understanding.models.frozen_qwen_action import FrozenQwenAction, selected_answer_loss
from motion_understanding.models.qwen_candidate_action import evaluation_checkpoint_state
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import ReadOnlyRasters, controls, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease


def model_inputs(host, prefix, label):
    answer = host.processor.tokenizer.encode(label, add_special_tokens=False)
    answer.append(host.processor.tokenizer.eos_token_id)
    target = torch.tensor([answer], device=host.device)
    length = prefix['input_ids'].shape[1]
    inputs = {**prefix, 'input_ids': torch.cat([prefix['input_ids'], target], dim=1),
              'attention_mask': torch.ones(1, length + len(answer), device=host.device, dtype=torch.long),
              'mm_token_type_ids': torch.cat([prefix['mm_token_type_ids'], torch.zeros_like(target)], dim=1)}
    positions = torch.arange(length - 1, length + len(answer) - 1, device=host.device)
    return inputs, target, positions


def loss_from_pixel_values(host, static_inputs, target, positions, pixel_values):
    inputs = {**static_inputs, 'pixel_values': pixel_values}
    output = host.model(**inputs, logits_to_keep=positions, use_cache=False, return_dict=True)
    return selected_answer_loss(output.logits, target)


def directional_audit(host, prefix, label, checkpoint_training, dtype):
    inputs, target, positions = model_inputs(host, prefix, label)
    source = inputs['pixel_values'].detach().clone()
    if dtype is not None:
        source = source.to(dtype)
    source = source.requires_grad_(True)
    mode = nullcontext() if checkpoint_training else evaluation_checkpoint_state(host.checkpoint_layers)
    with mode, torch.enable_grad():
        value = loss_from_pixel_values(host, {**inputs, 'pixel_values': source}, target, positions, source)
        gradient, = torch.autograd.grad(value, source)
    if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
        raise RuntimeError('Missing or nonfinite Qwen pixel gradient')
    direction = gradient / gradient.abs().max()
    expected = float((gradient.float() * direction.float()).sum())
    rows = []
    mode = nullcontext() if checkpoint_training else evaluation_checkpoint_state(host.checkpoint_layers)
    with mode, torch.no_grad():
        for epsilon in (.002, .01, .05, .1):
            high = loss_from_pixel_values(host, {**inputs, 'pixel_values': source}, target, positions,
                                          source + epsilon * direction)
            low = loss_from_pixel_values(host, {**inputs, 'pixel_values': source}, target, positions,
                                         source - epsilon * direction)
            finite_difference = float((high - low) / (2 * epsilon))
            rows.append({'epsilon': epsilon, 'loss_plus': float(high), 'loss_minus': float(low),
                         'finite_difference': finite_difference, 'autograd_derivative': expected,
                         'relative_error': abs(finite_difference - expected) / max(abs(expected), 1e-12)})
    return {'source_dtype': str(source.dtype), 'loss': float(value.detach()),
            'gradient_norm': float(gradient.float().norm()),
            'gradient_max': float(gradient.float().abs().max()),
            'checkpoint_layers_training': checkpoint_training, 'probes': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    parser.add_argument('--frames', type=int, default=2)
    args = parser.parse_args()
    root = args.root
    folder = root / 'audits/qwen_precision_v2'
    if (folder / 'result.json').exists():
        raise RuntimeError('Audit already exists; use a new version for another run')
    config = json.loads((root / 'config.json').read_text())
    manifest_path, manifest = load_manifest(root, 'tiny')
    immutable_json(folder / 'contract.json', {'config': config, 'manifest_sha256': file_hash(manifest_path),
        'clip_id': manifest['clips'][0]['id'], 'label': manifest['clips'][0]['action'], 'gpu': args.gpu,
        'provenance': code_provenance(), 'command': shlex.join([sys.executable, *sys.argv]),
        'scope': 'post-processor frozen Qwen model loss; train-only; bounded frame subset',
        'frames': args.frames,
        'epsilons': [.002, .01, .05, .1], 'dtypes': ['torch.float32', 'torch.bfloat16']})
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid):
        colors, _, _, _ = controls(config)
        host = FrozenQwenAction(config['model'])
        batch = ReadOnlyRasters(config['baseline_root'], manifest, 'cuda:0')[0]
        if args.frames < 1 or args.frames > len(batch['cache']['shape']):
            raise ValueError('frames must be positive and bounded by the cached sequence')
        images = render_colors(colors['gray'], batch['cache'])[:args.frames]
        prompt = direct_prompt(manifest['action_labels'])
        prefix = host.inputs(images, prompt)
        started = time.monotonic()
        result = {'sequence_id': batch['record']['id'], 'label': batch['record']['action'],
                  'prompt_sha256': file_hash(root / 'prompts.json'),
                  'float32_source': {}, 'bfloat16_source': {}, 'wall_seconds': None}
        for name, dtype in [('float32_source', torch.float32), ('bfloat16_source', torch.bfloat16)]:
            for checkpoint_training in (True, False):
                key = f'checkpoint_training_{str(checkpoint_training).lower()}'
                result[name][key] = directional_audit(host, prefix, batch['record']['action'], checkpoint_training, dtype)
        host.assert_frozen()
        result['wall_seconds'] = time.monotonic() - started
        atomic_json(folder / 'result.json', result)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
