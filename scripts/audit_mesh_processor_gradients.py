"""CPU-only FP32 audit of color interpolation and the actual Qwen image processor."""
import argparse
import json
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
from run_mesh_accuracy import ReadOnlyRasters, load_manifest


def audit_segment(transform, colors):
    sample = colors.detach().clone().requires_grad_(True)
    output = transform(sample)
    # Accumulate the diagnostic scalar in FP64, retaining FP32 render/processing.
    loss = output.double().square().mean()
    gradient, = torch.autograd.grad(loss, sample)
    if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
        raise RuntimeError('Missing or nonfinite preprocessing gradient')
    direction = gradient / gradient.abs().max()
    expected = float((gradient.double() * direction.double()).sum())
    probes = []
    for epsilon in (.001, .01, .05):
        with torch.no_grad():
            high = transform(colors + epsilon * direction)
            low = transform(colors - epsilon * direction)
            measured = float((high.double().square().mean() - low.double().square().mean()) / (2 * epsilon))
        probes.append({'epsilon': epsilon, 'autograd': expected, 'finite_difference': measured,
                       'relative_error': abs(measured - expected) / max(abs(expected), 1e-12),
                       'output_change_max': float((high - low).abs().max())})
    return {'loss': float(loss.detach()), 'output_shape': list(output.shape), 'output_dtype': str(output.dtype),
            'gradient_norm': float(gradient.norm()), 'probes': probes,
            'passed': all(row['relative_error'] < .01 for row in probes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    config = json.loads((args.root / 'config.json').read_text())
    folder = args.root / 'audits/processor_fp32_v1'
    if (folder / 'result.json').exists():
        raise RuntimeError('Preserve the completed audit; use a new version for another run')
    manifest_path, manifest = load_manifest(args.root, 'tiny')
    immutable_json(folder / 'contract.json', {'config': config, 'manifest_sha256': file_hash(manifest_path),
        'clip_id': manifest['clips'][0]['id'], 'provenance': code_provenance(),
        'command': shlex.join([sys.executable, *sys.argv]), 'seed': 0,
        'device': 'cpu', 'model_weights_loaded': False, 'objective': 'mean squared output, FP64 accumulation',
        'relative_error_tolerance': .01, 'training_only': True})
    from transformers import AutoProcessor
    host = FrozenQwenAction.__new__(FrozenQwenAction)
    host.device, host.settings = torch.device('cpu'), config['model']
    host.processor = AutoProcessor.from_pretrained(config['model']['path'], local_files_only=True, trust_remote_code=False)
    batch = ReadOnlyRasters(config['baseline_root'], manifest, 'cpu')[0]
    with np.load(Path(config['baseline_root']) / 'topology.npz') as topology:
        count = len(topology['vertices'])
    gray = torch.tensor(config['appearance']['gray'], dtype=torch.float32).expand(count, 3).clone()
    prompt = action_prompt(manifest['action_labels'])
    started = time.monotonic()
    def renderer(colors):
        return render_colors(colors, batch['cache'])

    def processor(colors):
        return host.inputs(renderer(colors), prompt)['pixel_values']
    result = {'renderer': audit_segment(renderer, gray), 'renderer_and_processor': audit_segment(processor, gray),
              'wall_seconds': time.monotonic() - started, 'device': 'cpu',
              'scope': 'preprocessing only; does not validate VLM gradients or the HAR objective'}
    atomic_json(folder / 'result.json', result)
    print(json.dumps(result, indent=2))
    if not all(result[key]['passed'] for key in ('renderer', 'renderer_and_processor')):
        raise RuntimeError('FP32 preprocessing derivative audit failed')


if __name__ == '__main__':
    main()
