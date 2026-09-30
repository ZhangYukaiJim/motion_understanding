"""Eight fixed virtual-camera views of the frozen Phase 1 training clips."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from motion_understanding.models.frozen_qwen_action import action_prompt
from motion_understanding.models.qwen_candidate_action import QwenCandidateAction, evaluation_checkpoint_state
from motion_understanding.rendering.fixed_mesh import FixedMeshRasterizer, render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from run_mesh_appearance_demo import demo_gpu_lease

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1')
OUTPUT = Path('/data/yzhanghe/ntu_mesh_camera_views_v1')
# Includes the exact cached 0-degree original. Y is image-down in the MHR camera frame.
ANGLES = (0, -30, 30, -60, 60, -90, 90, 180)


def angle_name(degrees):
    return f'yaw_{degrees:+04d}'


def yaw_vertices(vertices, center, degrees):
    """Change viewpoint via the inverse virtual-camera orbit about one clip-wide pivot."""
    if degrees == 0:
        return vertices.copy()
    a = np.deg2rad(degrees)
    c, s = np.float32(np.cos(a)), np.float32(np.sin(a))
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
    return ((vertices - center) @ rotation.T + center).astype(np.float32)


def center_for_clip(clip):
    points = []
    for frame in clip['frames']:
        pose_path = Path(frame['pose_path'])
        if file_hash(pose_path) != frame['pose_sha256']:
            raise ValueError(f'Pose checksum mismatch: {pose_path}')
        with np.load(pose_path, allow_pickle=False) as pose:
            if 'pred_vertices' in pose:
                xyz = pose['pred_vertices'] + pose['pred_cam_t'][:, None, :3]
                if not np.isfinite(xyz).all() or xyz.ndim != 3:
                    raise ValueError(f'Invalid posed vertices: {pose_path}')
                points.extend(xyz.mean(axis=1))
    if not points:
        raise ValueError(f'No visible mesh in clip {clip["id"]}')
    return np.median(np.stack(points, axis=0), axis=0).astype(np.float32)


def contract_for(config, manifest_path, manifest, topology_path):
    return {'version': 1, 'split': 'train_only', 'official_test_used': False,
            'manifest': str(manifest_path), 'manifest_sha256': file_hash(manifest_path),
            'clip_ids': [row['id'] for row in manifest['clips']],
            'topology_sha256': file_hash(topology_path), 'baseline_root': config['baseline_root'],
            'render': config['render'], 'model': config['model'], 'gray': config['appearance']['gray'],
            'angles_degrees': list(ANGLES), 'rotation_axis': 'camera_y_image_down',
            'center': 'median_of_per_person_vertex_centroids_across_all_sampled_frames_per_clip',
            'rotation': 'vertices_prime = (vertices - center) @ R_y(angle).T + center',
            'camera': 'original intrinsics, origin, shading and projected scale; no reframing',
            'zero_view': 'byte_exact_copy_of_original_sparse_raster',
            'prompt': action_prompt(manifest['action_labels']), 'max_new_tokens': 32,
            'inference': 'greedy, no thinking, casefolded_exact_action_name',
            'frames': [json.loads((Path(config['baseline_root']) / 'poses' / row['id'] / 'clip.json').read_text())['frame_indices']
                       for row in manifest['clips']]}


def context(root=SOURCE, output=OUTPUT):
    config = json.loads((root / 'config.json').read_text())
    manifest_path = root / 'manifests/tiny.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('official_test_used') is not False or manifest['split'] != 'train' or len(manifest['clips']) != 16:
        raise ValueError('Only the frozen 16-clip training-only fixture is supported')
    topology_path = Path(config['baseline_root']) / 'topology.npz'
    contract = contract_for(config, manifest_path, manifest, topology_path)
    immutable_json(output / 'contract.json', contract)
    immutable_json(output / 'manifest.json', manifest)
    with np.load(topology_path, allow_pickle=False) as data:
        vertices, faces = data['vertices'].copy(), data['faces'].copy()
    return config, manifest, contract, vertices, faces


def render_view(rasterizer, clip, center, degrees, vertex_count, settings):
    height = settings['height'] * settings['supersample']
    width = settings['width'] * settings['supersample']
    buffers = {name: [] for name in ('pixel_indices', 'vertex_ids', 'weights', 'shade')}
    frame_areas = []
    for i, frame in enumerate(clip['frames']):
        with np.load(frame['pose_path'], allow_pickle=False) as pose:
            vertices = (pose['pred_vertices'] + pose['pred_cam_t'][:, None, :3]
                        if 'pred_vertices' in pose else np.empty((0, vertex_count, 3), np.float32))
        if vertices.shape[1:] != (vertex_count, 3):
            raise ValueError(f'Topology mismatch: {clip["id"]} frame {i}')
        turned = yaw_vertices(vertices, center, degrees)
        arrays = rasterizer.frame(turned, frame['intrinsic'], clip['image_size'])
        visible = arrays['valid']
        frame_areas.append(int(visible.sum()))
        buffers['pixel_indices'].append(np.flatnonzero(visible).astype(np.int32) + i * height * width)
        for name in ('vertex_ids', 'weights', 'shade'):
            buffers[name].append(arrays[name][visible])
    merged = {name: np.concatenate(data) for name, data in buffers.items()}
    merged['shape'] = np.asarray([len(clip['frames']), height, width], np.int32)
    merged['supersample'] = np.asarray(settings['supersample'], np.int32)
    return merged, frame_areas


def areas_of(cache):
    height, width = (int(x) for x in cache['shape'][1:])
    frames = int(cache['shape'][0])
    return np.bincount(cache['pixel_indices'] // (height * width), minlength=frames).tolist()


def validate_raster(path, marker, contract_id, source):
    meta = json.loads(marker.read_text())
    if meta['contract_id'] != contract_id or meta['source_sha256'] != file_hash(source) or meta['sha256'] != file_hash(path):
        raise ValueError(f'View cache provenance mismatch: {path}')
    return meta


def render_all(config, manifest, contract, vertices, faces, output, gpu):
    config = {**config, 'physical_gpu': gpu}
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    torch.set_num_threads(4)
    base = Path(config['baseline_root'])
    contract_id = fingerprint(contract)
    done = 0
    with demo_gpu_lease({**config, 'output_root': str(output)}, []):
        rasterizer = FixedMeshRasterizer(faces, config['render'])
        for row in manifest['clips']:
            clip_path = base / 'poses' / row['id'] / 'clip.json'
            clip = json.loads(clip_path.read_text())
            if [frame['source_frame_index'] for frame in clip['frames']] != clip['frame_indices']:
                raise ValueError('Temporal frame contract changed')
            center = center_for_clip(clip)
            for angle in ANGLES:
                path = output / 'rasters' / angle_name(angle) / f'{row["id"]}.npz'
                marker = path.with_suffix('.json')
                if marker.exists():
                    validate_raster(path, marker, contract_id, clip_path)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if angle == 0:
                        source_path = base / 'raster' / f'{row["id"]}.npz'
                        original = json.loads(source_path.with_suffix('.json').read_text())
                        if file_hash(source_path) != original['sha256']:
                            raise ValueError('Source raster checksum mismatch')
                        shutil.copyfile(source_path, path)
                        with np.load(path, allow_pickle=False) as data:
                            counts = areas_of(data)
                    else:
                        cache, counts = render_view(rasterizer, clip, center, angle, len(vertices), config['render'])
                        tmp = path.with_suffix('.part.npz')
                        np.savez_compressed(tmp, **cache)
                        tmp.replace(path)
                    atomic_json(marker, {'contract_id': contract_id, 'source_sha256': file_hash(clip_path),
                         'sha256': file_hash(path), 'center_xyz_camera': center.tolist(),
                         'yaw_degrees': angle, 'frame_areas_supersampled': counts,
                         'zero_foreground_frames': sum(value == 0 for value in counts)})
                done += 1
                atomic_json(output / 'render_status.json', {'done': done, 'expected': 128,
                        'last_clip': row['id'], 'last_angle': angle})
                print(f'RENDER {done}/128 {row["id"]} {angle:+d}', flush=True)
    atomic_json(output / 'render_status.json', {'state': 'complete', 'done': done, 'expected': 128})


def summarize(records, manifest, angles=ANGLES):
    ids = [row['id'] for row in manifest['clips']]
    expected = {(name, angle) for name in ids for angle in angles}
    by_key = {(row['sequence_id'], row['yaw_degrees']): row for row in records}
    if len(by_key) != len(records) or set(by_key) != expected:
        raise ValueError('Missing or duplicate clip/view evaluations')
    per_view = {}
    for angle in angles:
        rows = [by_key[name, angle] for name in ids]
        baseline = [by_key[name, 0] for name in ids]
        per_view[str(angle)] = {'correct': sum(bool(row['correct']) for row in rows), 'total': len(rows),
            'mean_visible_fraction': float(np.mean([r['visible_fraction'] for r in rows])),
            'zero_foreground_frames': sum(r['zero_foreground_frames'] for r in rows),
            'changed_predictions_vs_original': sum(a['parsed_label'] != b['parsed_label'] for a, b in zip(rows, baseline)),
            'incorrect_to_correct': sum(not b['correct'] and a['correct'] for a, b in zip(rows, baseline)),
            'correct_to_incorrect': sum(b['correct'] and not a['correct'] for a, b in zip(rows, baseline))}
    per_clip = []
    for row in manifest['clips']:
        name = row['id']
        views = [by_key[name, angle] for angle in angles]
        hits = [view['yaw_degrees'] for view in views if view['correct']]
        per_clip.append({'id': name, 'action': row['action'], 'correct_views': hits,
            'distinct_predictions': len(set(view['parsed_label'] for view in views)),
            'stable_prediction': len(set(view['parsed_label'] for view in views)) == 1,
            'original_correct': bool(by_key[name, 0]['correct'])})
    counts = Counter(row['parsed_label'] for row in records)
    return {'complete': True, 'training_only': True, 'total_clips': len(ids), 'angles_degrees': list(angles),
        'total_evaluations': len(records), 'per_view': per_view, 'per_clip': per_clip,
        'original_correct': per_view['0']['correct'],
        'best_fixed_view_correct': max(item['correct'] for item in per_view.values()),
        'best_fixed_angles': [int(a) for a, item in per_view.items() if item['correct'] == max(v['correct'] for v in per_view.values())],
        'oracle_any_correct': sum(bool(row['correct_views']) for row in per_clip),
        'rescued_by_oracle': sum(bool(row['correct_views']) and not row['original_correct'] for row in per_clip),
        'stable_clips': sum(row['stable_prediction'] for row in per_clip),
        'prediction_counts': {str(k): v for k, v in counts.items()}}


def evaluate_all(config, manifest, contract, vertices, output, gpu):
    config = {**config, 'physical_gpu': gpu}
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    torch.set_num_threads(4)
    labels = manifest['action_labels']
    prompt = contract['prompt']
    contract_id = fingerprint(contract)
    if json.loads((output / 'render_status.json').read_text()).get('state') != 'complete':
        raise ValueError('All 128 raster caches must complete before inference')
    with demo_gpu_lease({**config, 'output_root': str(output)}, []):
        host = QwenCandidateAction(config['model'])
        gray = torch.tensor(contract['gray'], dtype=torch.float32, device=host.device).expand(len(vertices), 3)
        with torch.inference_mode(), evaluation_checkpoint_state(host.checkpoint_layers):
            for angle in ANGLES:
                for clip in manifest['clips']:
                    name = clip['id']
                    record_path = output / 'predictions' / angle_name(angle) / f'{name}.json'
                    cache_path = output / 'rasters' / angle_name(angle) / f'{name}.npz'
                    marker = validate_raster(cache_path, cache_path.with_suffix('.json'), contract_id,
                                             Path(config['baseline_root']) / 'poses' / name / 'clip.json')
                    if record_path.exists():
                        record = json.loads(record_path.read_text())
                        if record['contract_id'] != contract_id or record['raster_sha256'] != marker['sha256']:
                            raise ValueError('Prediction provenance mismatch')
                        continue
                    with np.load(cache_path, allow_pickle=False) as data:
                        cache = {key: torch.from_numpy(data[key].copy()).to(host.device) for key in data.files}
                    images = render_colors(gray, cache)
                    response = host.generate(images, prompt, max_new_tokens=32)
                    parsed = next((label for label in labels if response.strip().casefold() == label.casefold()), None)
                    height, width = (int(n) for n in cache['shape'][1:])
                    record = {'contract_id': contract_id, 'raster_sha256': marker['sha256'],
                        'sequence_id': name, 'action': clip['action'], 'yaw_degrees': angle,
                        'response': response, 'parsed_label': parsed, 'correct': parsed == clip['action'],
                        'visible_fraction': len(cache['pixel_indices']) / (len(images) * height * width),
                        'zero_foreground_frames': marker['zero_foreground_frames'],
                        'prompt': prompt}
                    atomic_json(record_path, record)
                    done = sum(len(list((output / 'predictions' / angle_name(a)).glob('*.json'))) for a in ANGLES)
                    atomic_json(output / 'eval_status.json', {'state': 'running', 'done': done,
                        'expected': 128, 'last_clip': name, 'last_angle': angle})
                    print(f'INFER {done}/128 {name} {angle:+d}: {parsed}', flush=True)
        host.assert_frozen()
    rows = [json.loads((output / 'predictions' / angle_name(a) / f'{row["id"]}.json').read_text())
            for a in ANGLES for row in manifest['clips']]
    summary = summarize(rows, manifest)
    atomic_json(output / 'summary.json', summary)
    atomic_json(output / 'eval_status.json', {'state': 'complete', 'done': 128, 'expected': 128})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('render', 'evaluate'), required=True)
    parser.add_argument('--gpu', type=int, choices=(0, 1), required=True)
    parser.add_argument('--root', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    config, manifest, contract, vertices, faces = context(args.root, args.output)
    if args.stage == 'render':
        render_all(config, manifest, contract, vertices, faces, args.output, args.gpu)
    else:
        print(json.dumps(evaluate_all(config, manifest, contract, vertices, args.output, args.gpu), indent=2), flush=True)


if __name__ == '__main__':
    main()
