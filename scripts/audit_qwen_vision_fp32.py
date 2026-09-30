"""Compare true FP32 and BF16 vision weights on one bounded training fixture."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from motion_understanding.models.frozen_qwen_action import FrozenQwenAction, action_prompt
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import ReadOnlyRasters, append, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease


EPSILONS = (.1, .01, .001, .0001, .00001, .000001)


def load_vision(path):
    from safetensors import safe_open
    from transformers import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    path = Path(path)
    config = Qwen3_5Config.from_pretrained(path, local_files_only=True).vision_config
    config._attn_implementation = 'sdpa'
    vision = Qwen3_5VisionModel(config).float()
    index = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
    shards = defaultdict(list)
    for name, shard in index.items():
        if name.startswith('model.visual.'):
            shards[shard].append(name)
    state = {}
    for shard, names in shards.items():
        with safe_open(path / shard, framework='pt', device='cpu') as handle:
            for name in names:
                state[name.removeprefix('model.visual.')] = handle.get_tensor(name).float()
    vision.load_state_dict(state, strict=True)
    vision.requires_grad_(False)
    vision.eval()
    return vision


def scalar(vision, pixels, grid):
    # FP64 scalar accumulation reduces cancellation in small finite differences.
    return vision(pixels, grid_thw=grid, return_dict=True).pooler_output.double().square().mean()


def derivative_audit(vision, pixels, grid, directions=None):
    source = pixels.detach().float().clone().requires_grad_(True)
    value = scalar(vision, source, grid)
    gradient, = torch.autograd.grad(value, source)
    if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
        raise RuntimeError('Vision gradient is missing or nonfinite')
    if directions is None:
        generator = torch.Generator().manual_seed(0)
        random = torch.randn(source.shape, generator=generator).to(source.device)
        directions = {'fp32_gradient': gradient.detach() / gradient.abs().max(),
                      'seeded_random': random / random.abs().max()}
    results = {}
    with torch.no_grad():
        for name, direction in directions.items():
            expected = float((gradient.double() * direction.double()).sum())
            rows = []
            for epsilon in EPSILONS:
                high = scalar(vision, source + epsilon * direction, grid)
                low = scalar(vision, source - epsilon * direction, grid)
                difference = float((high - low) / (2 * epsilon))
                rows.append({'epsilon': epsilon, 'loss_plus': float(high), 'loss_minus': float(low),
                             'finite_difference': difference, 'autograd': expected,
                             'relative_error': abs(difference - expected) / max(abs(expected), 1e-12)})
            results[name] = rows
    if any(p.requires_grad or p.grad is not None for p in vision.parameters()):
        raise RuntimeError('Vision weights were not frozen')
    return {'weight_dtypes': sorted({str(p.dtype) for p in vision.parameters()}),
            'pixel_dtype': str(source.dtype), 'loss': float(value.detach()),
            'gradient_norm': float(gradient.norm()), 'probes': results}, directions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--frames', type=int, default=2)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    if not 1 <= args.frames <= 2:
        raise ValueError('This numerical audit is capped at two frames')
    folder = args.root / 'audits/qwen_true_fp32_vision_v1'
    if folder.exists():
        raise RuntimeError('Preserve previous audits; use a new version')
    config = json.loads((args.root / 'config.json').read_text())
    manifest_path, manifest = load_manifest(args.root, 'tiny')
    model_path = Path(config['model']['path'])
    download = json.loads((model_path / 'download_manifest.json').read_text())
    if download['revision'] != config['model']['revision'] or download['repo'] != config['model']['repo_id']:
        raise ValueError('Pinned checkpoint identity mismatch')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    immutable_json(folder / 'contract.json', {
        'config': config, 'manifest_sha256': file_hash(manifest_path),
        'clip': manifest['clips'][0]['id'], 'frames': args.frames, 'authorized_gpu': args.gpu,
        'model_download_manifest_sha256': file_hash(model_path / 'download_manifest.json'),
        'command': shlex.join([sys.executable, *sys.argv]), 'provenance': code_provenance(),
        'weights': ['float32', 'bfloat16'], 'inputs': 'float32 in both comparisons',
        'tf32': False, 'checkpointing': False, 'epsilons': EPSILONS,
        'scope': 'train-only synthetic vision scalar, not HAR-loss or generalization evidence',
        'directions': 'shared FP32-gradient and seeded-random directions'})
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid):
        from transformers import AutoProcessor
        host = FrozenQwenAction.__new__(FrozenQwenAction)
        host.device, host.settings = torch.device('cpu'), config['model']
        host.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        batch = ReadOnlyRasters(config['baseline_root'], manifest)[0]
        if args.frames > int(batch['cache']['shape'][0]):
            raise ValueError('Insufficient cached frames')
        with np.load(Path(config['baseline_root']) / 'topology.npz') as topology:
            gray = torch.tensor(config['appearance']['gray']).expand(len(topology['vertices']), 3)
        images = render_colors(gray, batch['cache'])[:args.frames]
        inputs = host.inputs(images, action_prompt(manifest['action_labels']))
        pixels, grid = inputs['pixel_values'].cuda(), inputs['image_grid_thw'].cuda()
        started = time.monotonic()
        vision = load_vision(model_path).cuda()
        torch.cuda.reset_peak_memory_stats()
        fp32, directions = derivative_audit(vision, pixels, grid)
        atomic_json(folder / 'fp32.json', fp32)
        vision.to(torch.bfloat16)
        bf16, _ = derivative_audit(vision, pixels, grid, directions)
        result = {'fp32': fp32, 'bf16': bf16, 'wall_seconds': time.monotonic() - started,
                  'peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'train_only': True, 'test_evaluation': False,
                  'scope': 'synthetic vision derivative only; does not validate full HAR loss'}
        atomic_json(folder / 'result.json', result)
        append(args.root / 'experiments.jsonl', {'trial_id': folder.name, 'artifact_path': str(folder),
               'authorized_gpu': args.gpu, 'wall_seconds': result['wall_seconds'],
               'decision': 'inspect_true_weight_precision_before_attribution'})
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
