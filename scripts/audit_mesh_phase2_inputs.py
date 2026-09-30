"""Audit real motion-cache inputs and actual two-instance raster visibility."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from motion_understanding.rendering.dynamic_mesh import render_instance_colors
from motion_understanding.rendering.fixed_mesh import FixedMeshRasterizer, render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import append, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease
from run_mesh_phase2_instances import InstanceInputs


def audit_inputs(root):
    result = {}
    for split in ('train_probe', 'val'):
        _, manifest = load_manifest(root, split)
        source = InstanceInputs(root, manifest)
        people_frames, motion_frames, multi = 0, 0, 0
        for row in manifest['clips']:
            features, _ = source.load(row['id'], 'cpu')
            people_frames += int(features['person_counts'].sum())
            motion_frames += int(features['speed_valid'].sum())
            multi += int(features['person_counts'].max() > 1)
        result[split] = {'clips': len(manifest['clips']), 'people_frames': people_frames,
                         'valid_speed_people_frames': motion_frames, 'multiperson_clips': multi,
                         'feature_contract_id': source.feature_id, 'raster_contract_id': source.raster_id,
                         'input_hashes': source.hashes}
        print(f'{split}: {len(manifest["clips"])} real cache pairs validated', flush=True)
    return result


def audit_occlusion(device='cuda:0'):
    settings = {'height': 32, 'width': 32, 'supersample': 1,
                'ambient': .35, 'diffuse': .65, 'znear': .05, 'zfar': 50.}
    faces = np.array([[0, 1, 2]], np.int32)
    rasterizer = FixedMeshRasterizer(faces, settings, device)
    intrinsic = np.array([[32, 0, 16], [0, 32, 16], [0, 0, 1]], np.float32)
    near = np.array([[-.6, -.6, 2.], [.6, -.6, 2.], [0, .6, 2.]], np.float32)
    far = near * 1.5
    geometry = [np.stack([near, far]), np.stack([far, near]), near[None], np.empty((0, 3, 3), np.float32)]
    arrays = {name: [] for name in ('pixel_indices', 'instance_ids', 'vertex_ids', 'weights', 'shade')}
    visible_instances, visible_pixels = [], []
    for frame, vertices in enumerate(geometry):
        cache = rasterizer.frame(vertices, intrinsic, (32, 32), preserve_instances=True)
        valid = cache['valid']
        arrays['pixel_indices'].append(np.flatnonzero(valid).astype(np.int32) + frame*1024)
        for key in arrays.keys() - {'pixel_indices'}:
            arrays[key].append(cache[key][valid])
        visible_instances.append(np.unique(cache['instance_ids'][valid]).tolist())
        visible_pixels.append(int(valid.sum()))
    if visible_instances != [[0], [1], [0], []] or min(visible_pixels[:3]) < 50:
        raise AssertionError(f'Unexpected actual raster visibility: {visible_instances}, {visible_pixels}')
    cache = {key: torch.from_numpy(np.concatenate(value)).to(device) for key, value in arrays.items()}
    cache.update(version=torch.tensor(2, device=device), shape=torch.tensor([4, 32, 32], device=device),
                 supersample=torch.tensor(1, device=device))
    gray = torch.tensor([.62, .65, .68], device=device).expand(3, 3)
    expected = render_colors(gray, cache)
    if not torch.equal(expected, render_instance_colors(gray.expand(4, 2, 3, 3), cache)):
        raise AssertionError('Actual multi-instance raster failed exact Gray parity')
    colors = torch.zeros((4, 2, 3, 3), device=device)
    colors[0, 0, :, 0], colors[1, 1, :, 1], colors[2, 0, :, 2] = 1., 1., 1.
    colors.requires_grad_()
    images = render_instance_colors(colors, cache)
    for frame, channel in enumerate((0, 1, 2)):
        others = [c for c in range(3) if c != channel]
        if images[frame, channel].count_nonzero() != visible_pixels[frame] or images[frame, others].count_nonzero():
            raise AssertionError('Rendered colors leak across visible instances, frames or channels')
    if images[3].count_nonzero():
        raise AssertionError('Empty frame must remain black')
    for frame, person, channel in ((0, 0, 0), (1, 1, 1), (2, 0, 2)):
        gradient, = torch.autograd.grad(images[frame, channel].sum(), colors, retain_graph=True)
        support = torch.zeros_like(gradient, dtype=torch.bool)
        support[frame, person, :, channel] = True
        if (gradient[support] <= 0).any() or gradient[~support].count_nonzero():
            raise AssertionError('Color gradients leak to hidden, missing or other-frame instances')
    return {'visible_instances': visible_instances, 'visible_pixels': visible_pixels,
            'exact_gray_parity': True, 'frame_person_channel_isolation': True,
            'gradient_support_matches_visible_instances': True,
            'empty_frame_black': True, 'primitive': 'two overlapping triangles at different depths',
            'scope': 'actual nvdiffrast fixture; no VLM or HAR-loss gradient claim'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--stage', choices=['inputs', 'occlusion'], required=True)
    parser.add_argument('--gpu', type=int, choices=[0, 1], default=1)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    torch.set_num_threads(4)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu) if args.stage == 'occlusion' else ''
    config = json.loads((args.root/'config.json').read_text())
    folder = args.root/'audits'/f'phase2_{args.stage}_v1'
    if folder.exists():
        raise RuntimeError('Preserve the existing audit; use a new version')
    immutable_json(folder/'contract.json', {'provenance': code_provenance(),
        'command': shlex.join([sys.executable, *sys.argv]), 'stage': args.stage,
        'physical_gpu': args.gpu if args.stage == 'occlusion' else None,
        'test_evaluation': False, 'automatic_skeletonllm_resume': False})
    started = time.monotonic()
    lease = demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid,
                           minimum_free_gib=2) if args.stage == 'occlusion' else nullcontext()
    try:
        with lease:
            if args.stage == 'occlusion':
                torch.cuda.set_per_process_memory_fraction(.10)
                torch.cuda.reset_peak_memory_stats()
                result = audit_occlusion()
                result['peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
            else:
                result = audit_inputs(args.root)
        result.update(complete=True, wall_seconds=time.monotonic()-started)
        atomic_json(folder/'result.json', result)
    except Exception as exc:
        atomic_json(folder/'FAILED.json', {'type': type(exc).__name__, 'reason': str(exc),
                    'wall_seconds': time.monotonic()-started})
        raise
    append(args.root/'experiments.jsonl', {'trial_id': folder.name, 'artifact_path': str(folder),
        'authorized_gpu': args.gpu if args.stage == 'occlusion' else None,
        'wall_seconds': result['wall_seconds'], 'decision': 'phase2_input_validation_only_no_accuracy_claim'})
    print('Audit complete:', folder)


if __name__ == '__main__':
    main()
