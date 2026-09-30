"""Separate GPU renderer differences from repeated frozen-host generation drift."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import torch

from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.rendering.dynamic_mesh import render_instance_colors
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import ReadOnlyRasters, controls, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease
from run_mesh_phase2_instances import InstanceInputs


FIXTURES = ('S012C001P019R001A003', 'S006C001P019R001A049', 'S011C003P019R002A055')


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
    path, manifest = load_manifest(args.root, 'train_probe')
    folder = args.root/'audits/gray_replay_v1'
    if folder.exists():
        raise ValueError('Preserve prior renderer/generation replay audits')
    immutable_json(folder/'contract.json', {'config': config, 'provenance': code_provenance(),
        'command': shlex.join([sys.executable, *sys.argv]), 'manifest_sha256': file_hash(path),
        'fixtures': FIXTURES, 'selection': 'Three training clips whose Gray labels changed across Phase0/Phase2',
        'training_only': True, 'test_evaluation': False, 'seed': 0})
    started = time.monotonic()
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid):
        tables, _, _, _ = controls(config)
        host = QwenCandidateAction(config['model'])
        source = InstanceInputs(args.root, manifest)
        legacy = ReadOnlyRasters(config['baseline_root'], manifest, host.device)
        prompt = direct_prompt(manifest['action_labels'])
        by_id = {row['id']: index for index, row in enumerate(manifest['clips'])}
        results = []
        for name in FIXTURES:
            features, cache = source.load(name, host.device)
            t, m, v = features['speed'].shape
            old_images = render_colors(tables['gray'], legacy[by_id[name]]['cache'])
            new_images = render_instance_colors(tables['gray'].expand(t, m, v, 3), cache)
            with torch.no_grad():
                old_inputs = host.inputs(old_images, prompt)
                new_inputs = host.inputs(new_images, prompt)
                equal_inputs = {key: torch.equal(old_inputs[key], new_inputs[key]) for key in old_inputs}
                responses = [host.generate(images, prompt, max_new_tokens=192)
                             for images in (old_images, new_images, old_images)]
            results.append({'id': name, 'gpu_pixel_equal': torch.equal(old_images, new_images),
                'gpu_pixel_max_difference': float((old_images-new_images).abs().max()),
                'processor_inputs_equal': equal_inputs, 'responses_legacy_instance_legacy': responses,
                'same_responses': len(set(responses)) == 1})
        result = {'complete': True, 'fixtures': results, 'training_only': True,
            'wall_seconds': time.monotonic()-started, 'peak_memory_gib': torch.cuda.max_memory_allocated()/2**30,
            'interpretation': 'Same-process replay only; compare preserved old/new responses separately. '
                              'This audit does not identify a cause of any cross-process difference.'}
        atomic_json(folder/'result.json', result)
        host.assert_frozen()
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
