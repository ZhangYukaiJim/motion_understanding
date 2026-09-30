"""Independent train-only gradient audit; never modifies the original pilot."""
from contextlib import contextmanager, nullcontext
import argparse
import json
import os
from pathlib import Path
import time

import torch

from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import ReadOnlyRasters, controls, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease


@contextmanager
def layer_mode(layers, training):
    before = [layer.training for layer in layers]
    try:
        for layer in layers:
            layer.training = training
        yield
    finally:
        for layer, state in zip(layers, before):
            layer.training = state


def audit(host, gray, cache, label, labels, deadline):
    def forward(colors, grad_enabled, checkpoint_training, derivative=False):
        if time.monotonic() >= deadline:
            raise TimeoutError('Gradient-mode audit time budget reached')
        with layer_mode(host.checkpoint_layers, checkpoint_training), (torch.enable_grad() if grad_enabled else torch.no_grad()):
            sample = colors.detach().clone().requires_grad_(grad_enabled)
            loss = host.loss(render_colors(sample, cache), label, labels)
            gradient = torch.autograd.grad(loss, sample)[0].detach() if derivative else None
            value = float(loss.detach())
        return value, gradient

    value, gradient = forward(gray, True, True, derivative=True)
    if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
        raise RuntimeError('Missing/invalid real-VLM color gradient')
    zero = {'train_grad': [forward(gray, True, True)[0] for _ in range(2)],
            'train_no_grad': [forward(gray, False, True)[0] for _ in range(2)],
            'eval_no_grad': [forward(gray, False, False)[0] for _ in range(2)]}
    directions = {'gradient': gradient / gradient.abs().max(), 'global_tint': torch.ones_like(gray)}
    results = []
    for direction_name, direction in directions.items():
        expected = float((gradient * direction).sum())
        for grad_enabled in (True, False):
            for epsilon in (.0002, .002, .01, .05):
                high, _ = forward(gray + epsilon * direction, grad_enabled, True)
                low, _ = forward(gray - epsilon * direction, grad_enabled, True)
                results.append({'direction': direction_name, 'epsilon': epsilon, 'checkpoint_layers_training': True,
                                'grad_enabled_forward': grad_enabled, 'loss_plus': high, 'loss_minus': low,
                                'finite_difference': (high-low)/(2*epsilon), 'autograd_derivative': expected})
    host.assert_frozen()
    return {'reference_loss': value, 'gradient_norm': float(gradient.norm()), 'same_input_forward_parity': zero,
            'directions': results, 'decision': 'inspect_mode_parity_and_epsilon_dependence_before_scaling',
            'bf16_finite_difference_caution': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    config = json.loads((args.root / 'config.json').read_text())
    folder = args.root / 'audits/gradient_modes_v2'
    if (folder / 'result.json').exists():
        raise RuntimeError('Audit result already exists; choose a new version for another run')
    manifest_path, manifest = load_manifest(args.root, 'tiny')
    immutable_json(folder / 'contract.json', {'config': config, 'manifest_sha256': file_hash(manifest_path),
        'clip_id': manifest['clips'][0]['id'], 'provenance': code_provenance(), 'diagnostic_train_only': True,
        'max_seconds': 600, 'physical_gpu': args.gpu})
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    runtime = {**config, 'physical_gpu': args.gpu}
    with demo_gpu_lease(runtime, args.allow_gpu_pid):
        tables, _, _, _ = controls(config)
        host = QwenCandidateAction(config['model'])
        batch = ReadOnlyRasters(config['baseline_root'], manifest, 'cuda:0')[0]
        result = audit(host, tables['gray'], batch['cache'], batch['record']['action'], manifest['action_labels'], time.monotonic()+600)
        atomic_json(folder / 'result.json', result)


if __name__ == '__main__':
    main()
