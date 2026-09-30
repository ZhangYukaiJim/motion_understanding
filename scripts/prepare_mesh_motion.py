"""Build read-only-input motion features and new instance-aware raster caches."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from motion_understanding.data.mesh_motion import associate_tracks, vertex_speeds
from motion_understanding.rendering.fixed_mesh import FixedMeshRasterizer, render_colors
from motion_understanding.rendering.dynamic_mesh import render_instance_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import load_manifest
from run_mesh_appearance_demo import demo_gpu_lease

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data_preprocessing/src'))
from preprocessing.datasets.ntu_rgbd import load_ntu_skeleton  # noqa: E402


def specification(config):
    baseline = Path(config['baseline_root'])
    sources = ['scripts/prepare_mesh_motion.py', 'src/motion_understanding/data/mesh_motion.py',
               'src/motion_understanding/rendering/fixed_mesh.py', 'src/motion_understanding/rendering/dynamic_mesh.py',
               'data_preprocessing/src/preprocessing/datasets/ntu_rgbd.py']
    return {'version': 1, 'raster_version': 2, 'render': config['render'],
            'pose_contract_sha256': file_hash(baseline / 'pose_contract.json'),
            'topology_sha256': file_hash(baseline / 'topology.npz'),
            'sources': {p: file_hash(ROOT / p) for p in sources},
            'association': 'exact integer NTU body ID, unique bbox assignment within 1 pixel',
            'coordinates': 'fitted camera xyz = pred_vertices + pred_cam_t; metres',
            'speed': 'backward vertex displacement / positive adjacent sampled timestamp gap',
            'invalid_pair_fallback': 'Gray at first frame, duplicate timestamp, missing/ambiguous identity or reappearance',
            'normalization': 'one global p95 speed over valid vertices of training probe; never per-frame or validation fitted',
            'slot_contract': 'frame-local instance index; track IDs only associate motion, never network features'}


def features(clip, vertices, padding):
    skeleton = load_ntu_skeleton(clip['skeleton_path'])
    world, tracks, audits, times = [], [], [], []
    hashes = {}
    for frame in clip['frames']:
        path = Path(frame['pose_path'])
        hashes[str(path)] = file_hash(path)
        if hashes[str(path)] != frame['pose_sha256']:
            raise ValueError(f'Input pose checksum changed: {path}')
        with np.load(path, allow_pickle=False) as pose:
            if 'pred_vertices' in pose:
                xyz = pose['pred_vertices'] + pose['pred_cam_t'][:, None, :3]
                ids, audit = associate_tracks(skeleton, frame['source_frame_index'], pose['bbox'],
                                              tuple(frame['image_size']), padding)
            else:
                xyz, ids = np.empty((0, vertices, 3), np.float32), np.empty(0, np.int64)
                audit = {'state': 'no_people', 'unmatched': 0}
        if xyz.shape != (frame['person_count'], vertices, 3):
            raise ValueError('Pose/metadata shape mismatch')
        world.append(xyz)
        tracks.append(ids)
        audits.append(audit)
        times.append(frame['timestamp'])
    speed, valid = vertex_speeds(world, tracks, times)
    count = max(1, max(map(len, world)))
    result = {'world_xyz': np.zeros((len(times), count, vertices, 3), np.float32),
              'speed': np.zeros((len(times), count, vertices), np.float32),
              'speed_valid': np.zeros((len(times), count), bool),
              'track_ids': np.full((len(times), count), -1, np.int64),
              'person_counts': np.asarray(list(map(len, world)), np.int32),
              'timestamps': np.asarray(times, np.float64)}
    for i, xyz in enumerate(world):
        m = len(xyz)
        result['world_xyz'][i, :m] = xyz
        result['speed'][i, :m] = speed[i]
        result['speed_valid'][i, :m] = valid[i]
        result['track_ids'][i, :m] = tracks[i]
    audit = {'association': audits, 'pose_hashes': hashes,
             'skeleton_sha256': file_hash(clip['skeleton_path']),
             'people_frames': int(result['person_counts'].sum()),
             'valid_speed_people_frames': int(result['speed_valid'].sum()),
             'unmatched_people_frames': sum(x['unmatched'] for x in audits),
             'duplicate_times': int((np.diff(times) == 0).sum()), 'max_people': count}
    return result, audit


def save_arrays(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.part.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def raster_cache(clip, arrays, rasterizer, old_path, gray):
    settings = rasterizer.settings
    h, w = settings['height'] * settings['supersample'], settings['width'] * settings['supersample']
    buffers = {key: [] for key in ('pixel_indices', 'instance_ids', 'vertex_ids', 'weights', 'shade')}
    for i, frame in enumerate(clip['frames']):
        m = int(arrays['person_counts'][i])
        rendered = rasterizer.frame(arrays['world_xyz'][i, :m], frame['intrinsic'], frame['image_size'], preserve_instances=True)
        mask = rendered['valid']
        buffers['pixel_indices'].append(np.flatnonzero(mask).astype(np.int32) + i * h * w)
        for key in ('instance_ids', 'vertex_ids', 'weights', 'shade'):
            buffers[key].append(rendered[key][mask])
    cache = {key: np.concatenate(value) for key, value in buffers.items()}
    cache.update(shape=np.array([len(clip['frames']), h, w], np.int32),
                 supersample=np.array(settings['supersample'], np.int32), version=np.array(2, np.int32))
    with np.load(old_path, allow_pickle=False) as old:
        # This proves identical geometry, visibility, interpolation and shading.
        for key in ('pixel_indices', 'vertex_ids', 'weights', 'shade', 'shape', 'supersample'):
            if not np.array_equal(cache[key], old[key]):
                raise ValueError(f'Instance cache changed immutable raster field {key}: {clip["id"]}')
        tensors = {key: torch.from_numpy(value) for key, value in cache.items()}
        t, m, v = arrays['world_xyz'].shape[:3]
        static = torch.tensor(gray).expand(v, 3)
        expected = render_colors(static, {k: torch.from_numpy(old[k].copy()) for k in old.files})
        actual = render_instance_colors(static.expand(t, m, v, 3), tensors)
        if not torch.equal(actual, expected):
            raise ValueError('Constant instance colors fail exact Gray parity')
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--stage', choices=['features', 'rasters', 'normalize'], required=True)
    parser.add_argument('--split', choices=['train_probe', 'tiny', 'val'], default='train_probe')
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    config = json.loads((args.root / 'config.json').read_text())
    baseline = Path(config['baseline_root'])
    manifest_path, manifest = load_manifest(args.root, args.split)
    folder = args.root / 'motion_features_v1'
    contract = specification(config)
    immutable_json(folder / 'contract.json', contract)
    identifier = fingerprint(contract)
    immutable_json(folder / f'{args.split}_manifest.json', {'manifest': manifest, 'sha256': file_hash(manifest_path)})
    if args.stage == 'normalize':
        if args.split != 'train_probe':
            raise ValueError('Normalization only fits the frozen training probe')
        data = []
        source_hashes = {}
        for row in manifest['clips']:
            path = folder / 'features' / f'{row["id"]}.npz'
            marker = json.loads(path.with_suffix('.json').read_text())
            if marker['contract_id'] != identifier or marker['sha256'] != file_hash(path):
                raise ValueError('Invalid training motion features')
            source_hashes[row['id']] = marker['sha256']
            with np.load(path, allow_pickle=False) as values:
                data.append(values['speed'][values['speed_valid']].reshape(-1))
        values = np.concatenate(data)
        scale = float(np.quantile(values, .95))
        if not np.isfinite(values).all() or scale <= 0:
            raise ValueError('Invalid training speed normalization')
        immutable_json(folder / 'speed_normalization.json', {
            'source_manifest_sha256': file_hash(manifest_path), 'source_hashes': source_hashes,
            'training_only': True, 'count': len(values), 'quantile': .95, 'scale_m_per_second': scale,
            'max_m_per_second': float(values.max()), 'median_m_per_second': float(np.median(values))})
        print('Train-only speed p95:', scale, flush=True)
        return
    padding = json.loads((baseline / 'pose_contract.json').read_text())['data']['bbox_padding_fraction']
    with np.load(baseline / 'topology.npz') as topology:
        faces, vertices = topology['faces'].copy(), len(topology['vertices'])
    lease = demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid, minimum_free_gib=6) if args.stage == 'rasters' else nullcontext()
    started, reports = time.monotonic(), []
    with lease:
        rasterizer = FixedMeshRasterizer(faces, config['render']) if args.stage == 'rasters' else None
        for index, row in enumerate(manifest['clips']):
            clip_path = baseline / 'poses' / row['id'] / 'clip.json'
            clip = json.loads(clip_path.read_text())
            path = folder / args.stage / f'{row["id"]}.npz'
            marker = path.with_suffix('.json')
            if marker.exists():
                metadata = json.loads(marker.read_text())
                if metadata['contract_id'] != identifier or metadata['sha256'] != file_hash(path) or metadata['clip_sha256'] != file_hash(clip_path):
                    raise ValueError('Motion cache cannot resume after changed inputs or source')
            elif args.stage == 'features':
                arrays, report = features(clip, vertices, padding)
                save_arrays(path, arrays)
                metadata = {'contract_id': identifier, 'sha256': file_hash(path), 'clip_sha256': file_hash(clip_path), **report}
                atomic_json(marker, metadata)
            else:
                source = folder / 'features' / f'{row["id"]}.npz'
                feature_meta = json.loads(source.with_suffix('.json').read_text())
                if feature_meta['contract_id'] != identifier or feature_meta['sha256'] != file_hash(source):
                    raise ValueError('Rasterization requires verified motion features')
                with np.load(source, allow_pickle=False) as values:
                    arrays = dict(values)
                old_path = baseline / 'raster' / f'{row["id"]}.npz'
                cached = raster_cache(clip, arrays, rasterizer, old_path, config['appearance']['gray'])
                save_arrays(path, cached)
                metadata = {'contract_id': identifier, 'sha256': file_hash(path), 'clip_sha256': file_hash(clip_path),
                            'features_sha256': file_hash(source), 'old_cache_sha256': file_hash(old_path), 'exact_gray_parity': True}
                atomic_json(marker, metadata)
            reports.append({'id': row['id'], **metadata})
            atomic_json(folder / f'{args.stage}_{args.split}_status.json', {'completed': index + 1, 'expected': len(manifest['clips'])})
            print(f'{args.stage}/{args.split}: {index+1}/{len(manifest["clips"])} {row["id"]}', flush=True)
    atomic_json(folder / f'{args.stage}_{args.split}_summary.json', {
        'complete': True, 'clips': len(reports), 'reports': reports, 'wall_seconds': time.monotonic() - started,
        'provenance': code_provenance(), 'authorized_gpu': args.gpu if args.stage == 'rasters' else None})


if __name__ == '__main__':
    main()
