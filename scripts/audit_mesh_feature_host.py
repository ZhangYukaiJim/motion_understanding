"""Verify standalone frozen vision against the benchmark host before distillation."""
import argparse
import gc
import json
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from motion_understanding.data.mesh_rgb_teacher import (
    foreground_feature_loss, foreground_weights, pool_foreground, raster_foreground, read_aligned_rgb,
)
from motion_understanding.models.frozen_qwen_action import FrozenQwenAction, action_prompt
from motion_understanding.models.qwen_foreground_features import QwenForegroundFeatures
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import ReadOnlyRasters, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, choices=[0, 1], required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    config = json.loads((args.root/'config.json').read_text())
    path, manifest = load_manifest(args.root, 'tiny')
    folder = args.root/'audits/foreground_host_v1'
    if folder.exists():
        raise ValueError('Preserve existing feature-host audit')
    immutable_json(folder/'contract.json', {'config': config, 'provenance': code_provenance(),
        'command': shlex.join([sys.executable, *sys.argv]), 'manifest_sha256': file_hash(path),
        'clip': manifest['clips'][0]['id'], 'frames': 2, 'training_only': True,
        'test_evaluation': False, 'automatic_skeletonllm_resume': False,
        'scope': 'feature extraction parity and feature-loss sensitivity, not full-HAR gradient validation'})
    started = time.monotonic()
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid):
        host = FrozenQwenAction(config['model'])
        standalone = QwenForegroundFeatures(config['model'])
        original = host.model.model.visual
        for name, tensor in original.state_dict().items():
            copied = standalone.vision.state_dict()[name]
            if tensor.dtype != copied.dtype or not torch.equal(tensor, copied):
                raise ValueError(f'Standalone vision weight differs from benchmark host: {name}')
        for name, tensor in original.named_buffers():
            copied = dict(standalone.vision.named_buffers())[name]
            if tensor.dtype != copied.dtype or not torch.equal(tensor, copied):
                raise ValueError(f'Standalone vision buffer differs from benchmark host: {name}')
        batch = ReadOnlyRasters(config['baseline_root'], manifest, host.device)[0]
        cache = batch['cache']
        gray = torch.tensor(config['appearance']['gray'], device=host.device).expand(int(cache['vertex_ids'].max())+1, 3)
        images = render_colors(gray, cache)[:2]
        mask = raster_foreground(cache)[:2]
        clip = json.loads((Path(config['baseline_root'])/'poses'/batch['record']['id']/'clip.json').read_text())
        rgb = read_aligned_rgb(clip, tuple(mask.shape[-2:]))[:2].to(host.device)*mask
        with torch.no_grad():
            inputs = host.inputs(images, action_prompt(manifest['action_labels']))
            processed = standalone.processor.image_processor(images=list(images.unbind()), return_tensors='pt',
                do_rescale=False, input_data_format='channels_first', min_pixels=config['model']['min_pixels'],
                max_pixels=config['model']['max_pixels'])
            for key in ('pixel_values', 'image_grid_thw'):
                if not torch.equal(inputs[key], processed[key].to(host.device)):
                    raise ValueError('Feature-only preprocessing differs from benchmark processor')
            tokens = original(inputs['pixel_values'], grid_thw=inputs['image_grid_thw'], return_dict=True).pooler_output
            reference, reference_valid = pool_foreground(tokens, foreground_weights(mask, inputs['image_grid_thw'], original.spatial_merge_size))
            actual, valid, grid = standalone.features(images, mask)
            if not torch.equal(reference, actual) or not torch.equal(valid, reference_valid):
                raise ValueError('Standalone pooled visual features differ from benchmark host')
            target, target_valid, target_grid = standalone.features(rgb, mask)
            if not torch.equal(grid, target_grid) or not torch.equal(valid, target_valid):
                raise ValueError('RGB and mesh feature grids/visibility differ')
        host.assert_frozen()
        del host, original, tokens, inputs
        gc.collect()
        torch.cuda.empty_cache()
        source = images.detach().clone().requires_grad_(True)
        prediction, valid, _ = standalone.features(source, mask)
        loss = foreground_feature_loss(prediction, target.detach(), valid)
        gradient, = torch.autograd.grad(loss, source)
        if not torch.isfinite(gradient).all() or gradient.norm() == 0:
            raise RuntimeError('Missing/nonfinite foreground feature-loss image gradient')
        direction = gradient.detach()/gradient.abs().max()
        probes = []
        with torch.no_grad():
            for epsilon in (.001, .01, .03):
                changed = (images-epsilon*direction).clamp(0, 1)
                feature, valid, _ = standalone.features(changed, mask)
                probes.append({'epsilon': epsilon, 'loss': float(foreground_feature_loss(feature, target, valid))})
        result = {'complete': True, 'exact_weight_parity': True, 'exact_buffer_parity': True,
            'exact_preprocessing_parity': True, 'exact_pooled_feature_parity': True,
            'loss': float(loss.detach()), 'gradient_norm': float(gradient.norm()), 'descent_probes': probes,
            'grid': grid.tolist(), 'target_detached': not target.requires_grad,
            'wall_seconds': time.monotonic()-started,
            'peak_memory_gib': torch.cuda.max_memory_allocated()/2**30,
            'training_only': True, 'test_evaluation': False}
        standalone.assert_frozen()
        atomic_json(folder/'result.json', result)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
