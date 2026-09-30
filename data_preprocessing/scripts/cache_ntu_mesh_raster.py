"""Offline sparse raster cache for differentiable shared surface colors."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, gpu_lease, immutable_json, load_config

ROOT = Path(__file__).resolve().parents[2]


def cache_rasters(config, limit=0, split='all'):
    from motion_understanding.rendering.fixed_mesh import FixedMeshRasterizer
    root = Path(config['output_root'])
    with np.load(root / 'topology.npz') as topology:
        faces = topology['faces']
        vertex_count = len(topology['vertices'])
    rasterizer = FixedMeshRasterizer(faces, config['render'])
    contract = {'render': config['render'], 'topology_sha256': file_hash(root / 'topology.npz'), 'version': 1}
    contract_id = fingerprint(contract)
    immutable_json(root / 'raster_contract.json', contract)
    if split == 'test':
        rows = json.loads(Path(config['data']['test_manifest']).read_text())['clips']
        clips = [(r['sequence_id'], r) for r in rows]
    else:
        rows = []
        for name in ('train', 'val') if split == 'all' else (split,):
            rows += json.loads((root / 'manifests' / f'{name}.json').read_text())['clips']
        clips = [(r['id'], None) for r in rows]
    if limit:
        clips = clips[:limit]
    output = root / 'raster'
    output.mkdir(exist_ok=True)
    for number, (name, clip) in enumerate(clips, 1):
        if clip is None:
            clip = json.loads((root / 'poses' / name / 'clip.json').read_text())
        path = output / f'{name}.npz'
        marker = path.with_suffix('.json')
        source_hash = fingerprint(clip)
        if marker.exists():
            prior = json.loads(marker.read_text())
            if prior['contract_id'] != contract_id or prior['source_sha256'] != source_hash or prior['sha256'] != file_hash(path):
                raise ValueError(f'Raster cache mismatch: {name}')
            continue
        buffers = {key: [] for key in ('pixel_indices', 'vertex_ids', 'weights', 'shade')}
        h = config['render']['height'] * config['render']['supersample']
        w = config['render']['width'] * config['render']['supersample']
        for i, frame in enumerate(clip['frames']):
            with np.load(frame['pose_path']) as pose:
                vertices = pose['pred_vertices'] + pose['pred_cam_t'][:, None, :3] if 'pred_vertices' in pose else np.empty((0, vertex_count, 3), np.float32)
            if vertices.shape[1:] != (vertex_count, 3):
                raise ValueError(f'Topology mismatch: {name}')
            arrays = rasterizer.frame(vertices, frame['intrinsic'], clip['image_size'])
            mask = arrays['valid']
            buffers['pixel_indices'].append(np.flatnonzero(mask).astype(np.int32) + i * h * w)
            for key in ('vertex_ids', 'weights', 'shade'):
                buffers[key].append(arrays[key][mask])
        merged = {key: np.concatenate(value) for key, value in buffers.items()}
        merged['shape'] = np.array([len(clip['frames']), h, w], np.int32)
        merged['supersample'] = np.array(config['render']['supersample'], np.int32)
        temp = path.with_suffix('.part.npz')
        np.savez_compressed(temp, **merged)
        temp.replace(path)
        atomic_json(marker, {'contract_id': contract_id, 'source_sha256': source_hash, 'sha256': file_hash(path),
                            'visible_samples': len(merged['pixel_indices']), 'frame_indices': clip['frame_indices']})
        print(f'Raster {number}/{len(clips)} {name}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--split', choices=['all', 'train', 'val', 'test'], default='all')
    args = parser.parse_args()
    config = load_config(args.config)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(config['physical_gpu'])
    with gpu_lease(config):
        cache_rasters(config, args.limit, args.split)
