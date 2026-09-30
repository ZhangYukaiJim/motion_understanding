"""Audited NTU seen-class mesh extraction; independent of running benchmarks."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'data_preprocessing/src'))
from preprocessing.datasets.ntu_rgbd import (NTUSampleId, NTU60_CLASSES, NTU60_CS_TRAIN_SUBJECTS,
    NTU60_SPLIT_PRESETS, load_ntu_skeleton, load_official_missing_skeleton_ids)
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, gpu_lease, immutable_json, load_config


def sample_indices(length, frames=12, seed=0):
    import torch
    if length <= 0 or frames <= 0:
        raise ValueError('Frame counts must be positive')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    if frames == 1:
        return [length // 2]
    if length == frames:
        return list(range(length))
    if length < frames:
        return torch.randint(length, (frames,), generator=generator).sort().values.tolist()
    boundaries = torch.linspace(0, length, frames + 1)
    return [int(torch.randint(int(boundaries[i].floor()), min(length, int(boundaries[i + 1].ceil())),
                              (1,), generator=generator)) for i in range(frames)]


def select_balanced(rows, per_class, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row['action_id']].append(row)
    if len(groups) != 48:
        raise ValueError(f'Expected all 48 seen classes, got {len(groups)}')
    chosen = {}
    rng = random.Random(seed)
    for action, candidates in sorted(groups.items()):
        buckets = defaultdict(list)
        for row in sorted(candidates, key=lambda r: r['id']):
            buckets[(row['camera'], row['setup'], row['subject'])].append(row)
        keys = sorted(buckets)
        rng.shuffle(keys)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        ordered = []
        while any(buckets.values()):
            for key in keys:
                if buckets[key]:
                    ordered.append(buckets[key].pop())
        if len(ordered) < per_class:
            raise ValueError(f'Not enough paired videos for class {action}: {len(ordered)}')
        chosen[action] = ordered[:per_class]
    return [chosen[action][i] for i in range(per_class) for action in sorted(chosen)]


def inventory(config):
    data = config['data']
    output = Path(config['output_root']) / 'manifests'
    seen = set(range(1, 61)) - set(NTU60_SPLIT_PRESETS['ntu60_48_cs'])
    validation_subjects = set(data['validation_subjects'])
    if not validation_subjects or not validation_subjects < NTU60_CS_TRAIN_SUBJECTS:
        raise ValueError('Validation subjects must be a proper subset of official training subjects')
    test = json.loads(Path(data['test_manifest']).read_text())
    test_ids = {r['sequence_id'] for r in test['clips']}
    missing = load_official_missing_skeleton_ids()
    rgb = {}
    for path in sorted(Path(data['rgb_root']).rglob('*.avi')):
        name = path.stem.removesuffix('_rgb')
        if name in rgb:
            raise ValueError(f'Duplicate RGB ID: {name}')
        rgb[name] = path
    rows, excluded, used = [], [], set()
    for line in Path(data['annotations']).read_text().splitlines():
        original = json.loads(line)
        name = original['id']
        ids = NTUSampleId.parse(name)
        label = NTU60_CLASSES[ids.action - 1]
        if (name in used or name in test_ids or ids.action not in seen or
                ids.subject not in NTU60_CS_TRAIN_SUBJECTS or original['conversations'][-1]['value'] != label):
            raise ValueError(f'Invalid/duplicate/out-of-split annotation: {name}')
        used.add(name)
        skeleton = Path(data['skeleton_root']) / f'{name}.skeleton'
        reason = 'official_missing_skeleton' if name in missing else (
            'missing_rgb' if name not in rgb else 'missing_skeleton' if not skeleton.exists() else None)
        if reason:
            excluded.append({'id': name, 'reason': reason})
            continue
        rows.append({'id': name, 'action': label, 'action_id': ids.action, 'subject': ids.subject,
                     'camera': ids.camera, 'setup': ids.setup, 'repeat': ids.repeat,
                     'rgb_path': str(rgb[name]), 'skeleton_path': str(skeleton)})
    provenance = {'annotations_sha256': file_hash(data['annotations']),
                  'test_manifest_sha256': file_hash(data['test_manifest']), 'data': data, 'seed': config['seed']}
    for split, per_class in [('train', data['train_per_class']), ('val', data['val_per_class'])]:
        candidates = [r for r in rows if (r['subject'] in validation_subjects) == (split == 'val')]
        selected = select_balanced(candidates, per_class, config['seed'])
        immutable_json(output / f'{split}.json', {'split': split, 'provenance': provenance,
                       'action_labels': [NTU60_CLASSES[a - 1] for a in sorted(seen)], 'clips': selected})
    immutable_json(output / 'inventory.json', {'provenance': provenance, 'audited': len(used), 'paired': len(rows)})
    immutable_json(output / 'exclusions.json', excluded)
    immutable_json(output / 'test_ref.json', {'path': data['test_manifest'], 'sha256': file_hash(data['test_manifest']), 'count': len(test_ids)})
    print(json.dumps({'audited': len(used), 'paired': len(rows), 'excluded': len(excluded),
                      'train': 48 * data['train_per_class'], 'val': 48 * data['val_per_class']}), flush=True)


def export_topology(detector, root):
    import torch
    estimator = detector._load_estimator()
    head = estimator.model.head_pose
    device = next(head.parameters()).device
    zero = lambda count: torch.zeros((1, count), device=device)
    with torch.no_grad():
        vertices = head.mhr_forward(global_trans=zero(3), global_rot=zero(3), body_pose_params=zero(133),
            hand_pose_params=None, scale_params=zero(head.scale_comps.shape[0]), shape_params=zero(45), expr_params=zero(72))
    faces = head.faces.detach().cpu().numpy().astype(np.int32)
    vertices = vertices[0].detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(vertices).all() or faces.max() >= len(vertices):
        raise ValueError('Invalid neutral MHR topology')
    path = root / 'topology.npz'
    if path.exists():
        with np.load(path) as previous:
            if not np.array_equal(previous['faces'], faces) or not np.allclose(previous['vertices'], vertices, atol=1e-6):
                raise ValueError('Neutral topology changed')
    else:
        np.savez_compressed(path, vertices=vertices, faces=faces)
    return len(vertices)


def prepare(config, limit):
    import cv2
    from preprocessing.detectors.sam3d_body import SAM3DBodyWrapper
    from run_penn_action_mesh_demo import _intrinsic_from_detection
    root = Path(config['output_root'])
    records = []
    for split in ('train', 'val'):
        records += json.loads((root / 'manifests' / f'{split}.json').read_text())['clips']
    if limit:
        records = records[:limit]
    contract = {'data': config['data'], 'seed': config['seed'], 'version': 1}
    contract_id = fingerprint(contract)
    immutable_json(root / 'pose_contract.json', contract)
    detector = SAM3DBodyWrapper(config['data']['checkpoint_root'], repo_root=ROOT, device='cuda:0',
                               detector_name='none', bbox_thr=0.0, nms_thr=1.0, use_mask=False)
    vertex_count = export_topology(detector, root)
    started = time.monotonic()
    for number, record in enumerate(records, 1):
        folder = root / 'poses' / record['id']
        marker = folder / 'clip.json'
        if marker.exists():
            prior = json.loads(marker.read_text())
            if prior['contract_id'] != contract_id:
                raise ValueError('Pose contract mismatch')
            for frame in prior['frames']:
                if file_hash(frame['pose_path']) != frame['pose_sha256']:
                    raise ValueError('Pose cache checksum mismatch')
            continue
        skeleton = load_ntu_skeleton(record['skeleton_path'])
        capture = cv2.VideoCapture(record['rgb_path'])
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not capture.isOpened() or min(count, width, height) <= 0 or fps <= 0:
                raise ValueError(f'Invalid RGB video: {record["id"]}')
            indices = sample_indices(skeleton.num_frames, config['data']['frames'], config['seed'])
            if max(indices) >= count:
                raise ValueError(f'RGB/skeleton frame mismatch: {record["id"]}')
            frames = []
            for i, index in enumerate(indices):
                frame_dir = folder / 'frames' / f'{i:03d}'
                frame_dir.mkdir(parents=True, exist_ok=True)
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError(f'Cannot read {record["id"]} frame {index}')
                boxes = skeleton.bboxes_xyxy(index, image_size=(width, height), padding_fraction=config['data']['bbox_padding_fraction'])
                intrinsic, arrays = None, {}
                if len(boxes):
                    detections = detector.process_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bboxes_xyxy=boxes)
                    if len(detections) != len(boxes):
                        raise ValueError('MHR detection/person mismatch')
                    arrays = detector.stack_pose_arrays(detections)
                    if arrays['pred_vertices'].shape != (len(boxes), vertex_count, 3):
                        raise ValueError('MHR topology mismatch')
                    if any(not np.isfinite(arrays[k]).all() for k in ('pred_vertices', 'pred_cam_t')):
                        raise ValueError('Nonfinite MHR geometry')
                    intrinsic = _intrinsic_from_detection(detections[0], image_size=(width, height)).tolist()
                path = frame_dir / 'mhr_pose.npz'
                temporary = frame_dir / 'mhr_pose.part.npz'
                np.savez_compressed(temporary, **arrays)
                temporary.replace(path)
                metadata = {'source_frame_index': index, 'sample_index': i, 'timestamp': index / fps,
                            'intrinsic': intrinsic, 'image_size': [width, height], 'person_count': len(boxes),
                            'pose_path': str(path), 'pose_sha256': file_hash(path),
                            'status': 'ok' if len(boxes) else 'missing_no_tracked_color_joints'}
                atomic_json(frame_dir / 'metadata.json', metadata)
                frames.append(metadata)
            atomic_json(marker, {**record, 'contract_id': contract_id, 'frames': frames,
                                'frame_indices': indices, 'video_frames': count, 'skeleton_frames': skeleton.num_frames,
                                'image_size': [width, height], 'fps': fps})
        finally:
            capture.release()
        atomic_json(root / 'prepare_status.json', {'state': 'running', 'completed': number, 'expected': len(records),
                    'last_clip': record['id'], 'elapsed_seconds': time.monotonic() - started})
        print(f'Mesh {number}/{len(records)} {record["id"]}', flush=True)
    atomic_json(root / 'prepare_status.json', {'state': 'complete', 'completed': len(records), 'expected': len(records), 'limit': limit})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--stage', choices=['inventory', 'prepare'], required=True)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(config['physical_gpu'])
    if args.stage == 'inventory':
        inventory(config)
    else:
        with gpu_lease(config):
            prepare(config, args.limit)


if __name__ == '__main__':
    main()
