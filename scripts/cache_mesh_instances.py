"""Augment immutable v1 rasters with instance IDs; retain original shading exactly."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from motion_understanding.rendering.fixed_mesh import FixedMeshRasterizer, render_colors
from motion_understanding.rendering.dynamic_mesh import render_instance_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from prepare_mesh_accuracy import code_provenance
from prepare_mesh_motion import save_arrays
from run_mesh_accuracy import load_manifest
from run_mesh_appearance_demo import demo_gpu_lease


def augment(clip, arrays, rasterizer, old_path, gray):
    cfg = rasterizer.settings
    h, w = cfg['height'] * cfg['supersample'], cfg['width'] * cfg['supersample']
    instances, shade_diffs = [], []
    with np.load(old_path, allow_pickle=False) as source:
        old = {key: source[key].copy() for key in source.files}
    frame_ids = old['pixel_indices'] // (h*w)
    for i, frame in enumerate(clip['frames']):
        count = int(arrays['person_counts'][i])
        current = rasterizer.frame(arrays['world_xyz'][i, :count], frame['intrinsic'], frame['image_size'], preserve_instances=True)
        visible = current['valid']
        positions = np.flatnonzero(visible).astype(np.int32) + i*h*w
        mask = frame_ids == i
        if not np.array_equal(positions, old['pixel_indices'][mask]):
            raise ValueError('New instance visibility differs from immutable cache')
        for key in ('vertex_ids', 'weights'):
            if not np.array_equal(current[key][visible], old[key][mask]):
                raise ValueError(f'New instance {key} differs from immutable cache')
        shade_diffs.append(float(np.max(np.abs(current['shade'][visible].astype(np.float32) - old['shade'][mask]), initial=0)))
        instances.append(current['instance_ids'][visible])
    result = {**old, 'instance_ids': np.concatenate(instances), 'version': np.array(2, np.int32)}
    t, m, v = arrays['world_xyz'].shape[:3]
    colors = torch.tensor(gray).expand(v, 3)
    expected = render_colors(colors, {key: torch.from_numpy(value) for key, value in old.items()})
    actual = render_instance_colors(colors.expand(t, m, v, 3), {key: torch.from_numpy(value) for key, value in result.items()})
    if not torch.equal(expected, actual):
        raise ValueError('Constant instance colors do not exactly reproduce Gray')
    return result, max(shade_diffs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--split', choices=['train_probe', 'val'], required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    config = json.loads((args.root / 'config.json').read_text())
    baseline, features = Path(config['baseline_root']), args.root / 'motion_features_v1'
    folder = args.root / 'motion_rasters_v2'
    manifest_path, manifest = load_manifest(args.root, args.split)
    contract = {'version': 2, 'render': config['render'], 'topology_sha256': file_hash(baseline / 'topology.npz'),
                'parent_feature_contract_sha256': file_hash(features / 'contract.json'),
                'retained_verbatim': ['pixel_indices', 'vertex_ids', 'weights', 'shade', 'shape', 'supersample'],
                'new_field': 'instance_ids from identical geometry, validated pixel/vertex/barycentric parity',
                'implementation_sha256': {str(path): file_hash(path) for path in [Path(__file__),
                    Path(__file__).resolve().parents[1] / 'src/motion_understanding/rendering/fixed_mesh.py',
                    Path(__file__).resolve().parents[1] / 'src/motion_understanding/rendering/dynamic_mesh.py']}}
    immutable_json(folder / 'contract.json', contract)
    immutable_json(folder / f'{args.split}_manifest.json', {'manifest': manifest, 'sha256': file_hash(manifest_path)})
    parent_id = fingerprint(json.loads((features / 'contract.json').read_text()))
    own_id = fingerprint(contract)
    with np.load(baseline / 'topology.npz') as topology:
        faces = topology['faces'].copy()
    reports = []
    started = time.monotonic()
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid, minimum_free_gib=6):
        torch.cuda.set_per_process_memory_fraction(.20)
        rasterizer = FixedMeshRasterizer(faces, config['render'])
        torch.cuda.reset_peak_memory_stats()
        for index, row in enumerate(manifest['clips']):
            clip_path = baseline / 'poses' / row['id'] / 'clip.json'
            feature_path = features / 'features' / f'{row["id"]}.npz'
            old_path = baseline / 'raster' / f'{row["id"]}.npz'
            old_meta = json.loads(old_path.with_suffix('.json').read_text())
            feature_meta = json.loads(feature_path.with_suffix('.json').read_text())
            if feature_meta['contract_id'] != parent_id or feature_meta['sha256'] != file_hash(feature_path):
                raise ValueError('Invalid parent motion features')
            if old_meta['sha256'] != file_hash(old_path):
                raise ValueError('Invalid parent raster cache')
            inputs = {'clip_sha256': file_hash(clip_path), 'features_sha256': feature_meta['sha256'],
                      'v1_raster_sha256': old_meta['sha256'], 'contract_id': own_id}
            path = folder / 'rasters' / f'{row["id"]}.npz'
            marker = path.with_suffix('.json')
            if marker.exists():
                report = json.loads(marker.read_text())
                if any(report[key] != value for key, value in inputs.items()) or report['sha256'] != file_hash(path):
                    raise ValueError('Cannot resume changed instance cache')
            else:
                clip = json.loads(clip_path.read_text())
                with np.load(feature_path, allow_pickle=False) as data:
                    arrays = dict(data)
                values, delta = augment(clip, arrays, rasterizer, old_path, config['appearance']['gray'])
                save_arrays(path, values)
                report = {**inputs, 'id': row['id'], 'sha256': file_hash(path), 'exact_gray_parity': True,
                          'discarded_recomputed_shade_max_delta': delta}
                atomic_json(marker, report)
            reports.append(report)
            atomic_json(folder / f'{args.split}_status.json', {'state': 'running', 'completed': index+1, 'expected': len(manifest['clips'])})
            print(f'{args.split} instance raster {index+1}/{len(manifest["clips"])}', flush=True)
        result = {'reports': reports, 'complete': True, 'wall_seconds': time.monotonic()-started,
                  'peak_memory_gib': torch.cuda.max_memory_allocated()/2**30,
                  'provenance': code_provenance(), 'command': sys.argv, 'physical_gpu': args.gpu}
        atomic_json(folder / f'{args.split}_summary.json', result)
        atomic_json(folder / f'{args.split}_status.json', {'state': 'complete', 'completed': len(reports)})


if __name__ == '__main__':
    main()
