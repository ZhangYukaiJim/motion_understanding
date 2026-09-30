"""Cache detached, aligned RGB foreground features for training clips only."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from motion_understanding.data.mesh_rgb_teacher import raster_foreground, read_aligned_rgb
from motion_understanding.models.qwen_foreground_features import QwenForegroundFeatures
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import ReadOnlyRasters, append, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease


SOURCES = ('scripts/prepare_mesh_rgb_targets.py', 'scripts/run_mesh_accuracy.py',
    'src/motion_understanding/data/mesh_rgb_teacher.py',
    'src/motion_understanding/models/qwen_foreground_features.py')


def training_manifest(root, config):
    path = Path(config['baseline_root'])/'manifests/train.json'
    train = json.loads(path.read_text())
    _, probe = load_manifest(root, 'train_probe')
    _, val = load_manifest(root, 'val')
    if train['split'] != 'train' or train['action_labels'] != probe['action_labels']:
        raise ValueError('Teacher targets must use the original seen-class training split')
    ids = [row['id'] for row in train['clips']]
    if len(ids) != len(set(ids)) or set(ids) & {row['id'] for row in val['clips']}:
        raise ValueError('Training/validation clip leakage or duplicate training clips')
    if any(row['action'] not in train['action_labels'] for row in train['clips']):
        raise ValueError('Training label outside seen classes')
    return path, {**train, 'official_test_used': False, 'training_only': True,
                  'parent_manifest_sha256': file_hash(path)}


def verify_feature_audit(root, config):
    audit = root/'audits/foreground_host_v1'
    result = json.loads((audit/'result.json').read_text())
    if not all(result.get(key) is True for key in ('complete', 'exact_weight_parity',
        'exact_buffer_parity', 'exact_preprocessing_parity', 'exact_pooled_feature_parity')):
        raise ValueError('Exact feature-host parity audit must pass before target extraction')
    contract = json.loads((audit/'contract.json').read_text())
    if contract['config']['model'] != config['model']:
        raise ValueError('Feature audit used a different model')
    repo = Path(__file__).resolve().parents[1]
    for source in SOURCES[-2:]:
        if contract['provenance']['source_sha256'][source] != file_hash(repo/source):
            raise ValueError('Feature preprocessing changed after its parity audit')
    return file_hash(audit/'result.json')


def validate_target(path, contract_id, clip_hash, rgb_hash, raster_hash):
    metadata = json.loads(path.with_suffix('.json').read_text())
    expected = {'contract_id': contract_id, 'clip_sha256': clip_hash,
                'rgb_sha256': rgb_hash, 'raster_sha256': raster_hash, 'sha256': file_hash(path)}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError('RGB target cannot resume after changed inputs or feature contract')
    with np.load(path, allow_pickle=False) as arrays:
        embedding, valid, grid = arrays['embedding'], arrays['valid'], arrays['grid']
        if (embedding.ndim != 2 or valid.shape != embedding.shape[:1]
                or valid.dtype != np.bool_ or grid.shape != (len(valid), 3)
                or min(embedding.shape) < 1 or embedding.dtype != np.float32
                or grid.dtype.kind not in 'iu' or (grid <= 0).any()
                or not np.isfinite(embedding).all()):
            raise ValueError('Malformed foreground teacher target')
    return metadata


def validate_target_contract(root, config):
    audit_hash = verify_feature_audit(root, config)
    parent, _ = training_manifest(root, config)
    folder = root/'phase4/targets_rgb_foreground_v1'
    signature = json.loads((folder/'contract.json').read_text())['signature']
    if (signature['config']['model'] != config['model']
            or signature['config']['render'] != config['render']
            or signature['training_manifest_sha256'] != file_hash(parent)
            or signature['feature_host_audit_sha256'] != audit_hash
            or signature['privileged_rgb_training_only'] is not True
            or signature['test_evaluation'] is not False):
        raise ValueError('Teacher cache does not match this frozen model/render/training split')
    repo = Path(__file__).resolve().parents[1]
    for name in SOURCES:
        if signature['source_sha256'][name] != file_hash(repo/name):
            raise ValueError('Teacher cache source changed; preserve it and create a new version')
    return signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, choices=[0, 1], required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    parser.add_argument('--limit', type=int, default=20, help='0 is the full training split; default is timing only')
    parser.add_argument('--wall-minutes', type=float, default=30)
    args = parser.parse_args()
    if args.limit < 0 or not 0 < args.wall_minutes <= 60:
        parser.error('Invalid target count or bounded extraction time')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    config = json.loads((args.root/'config.json').read_text())
    audit_hash = verify_feature_audit(args.root, config)
    path, manifest = training_manifest(args.root, config)
    output = args.root/'phase4/targets_rgb_foreground_v1'
    immutable_json(output/'train_manifest.json', manifest)
    provenance = code_provenance()
    signature = {'config': config, 'training_manifest_sha256': file_hash(path),
        'feature_host_audit_sha256': audit_hash, 'source_sha256': {p: provenance['source_sha256'][p] for p in SOURCES},
        'roi': 'Projected MHR silhouette; supersample fractional coverage; native full-frame geometry',
        'pooling': 'Per-frame coverage-weighted post-merge visual tokens, cosine loss over visible frames',
        'privileged_rgb_training_only': True, 'test_evaluation': False}
    contract_path = output/'contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text())['signature'] != signature:
        raise ValueError('Teacher cache source/config changed; use a new version')
    if not contract_path.exists():
        immutable_json(contract_path, {'signature': signature, 'provenance': provenance,
            'command': shlex.join([sys.executable, *sys.argv]), 'authorized_gpu': args.gpu})
    identifier = fingerprint(signature)
    dataset = ReadOnlyRasters(config['baseline_root'], manifest)
    limit = args.limit or len(dataset)
    if limit > len(dataset):
        raise ValueError('Requested more targets than training clips')
    started, completed = time.monotonic(), []
    deadline = started+args.wall_minutes*60
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid, minimum_free_gib=6):
        host = QwenForegroundFeatures(config['model'])
        torch.cuda.reset_peak_memory_stats()
        for index in range(limit):
            if time.monotonic() > deadline:
                raise TimeoutError('Teacher cache extraction cap reached; validated targets are resumable')
            batch = dataset[index]
            row, cache = batch['record'], batch['cache']
            baseline = Path(config['baseline_root'])
            clip_path = baseline/'poses'/row['id']/'clip.json'
            clip = json.loads(clip_path.read_text())
            if clip['rgb_path'] != row['rgb_path'] or clip['id'] != row['id']:
                raise ValueError('RGB and pose clip identity disagree')
            clip_hash, rgb_hash = file_hash(clip_path), file_hash(clip['rgb_path'])
            raster_hash = file_hash(baseline/'raster'/f'{row["id"]}.npz')
            target_path = output/'targets'/f'{row["id"]}.npz'
            if target_path.exists():
                metadata = validate_target(target_path, identifier, clip_hash, rgb_hash, raster_hash)
            else:
                mask = raster_foreground(cache)
                images = read_aligned_rgb(clip, tuple(mask.shape[-2:]))*mask
                with torch.no_grad():
                    pooled, valid, grid = host.features(images.to(host.device), mask.to(host.device))
                target_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = target_path.with_suffix('.part.npz')
                np.savez_compressed(temporary, embedding=pooled.detach().float().cpu().numpy(),
                    valid=valid.cpu().numpy(), grid=grid.cpu().numpy())
                temporary.replace(target_path)
                metadata = {'contract_id': identifier, 'sha256': file_hash(target_path),
                    'clip_sha256': clip_hash, 'rgb_sha256': rgb_hash, 'raster_sha256': raster_hash,
                    'visible_frames': int(valid.sum()), 'frames': len(valid)}
                atomic_json(target_path.with_suffix('.json'), metadata)
            completed.append({'id': row['id'], **metadata})
            atomic_json(output/'status.json', {'completed': len(completed), 'expected_this_run': limit,
                'training_clips': len(dataset), 'last_id': row['id']})
        host.assert_frozen()
        summary = {'complete': limit == len(dataset), 'timing_only': limit != len(dataset),
            'targets': len(completed), 'training_clips': len(dataset),
            'wall_seconds': time.monotonic()-started, 'peak_memory_gib': torch.cuda.max_memory_allocated()/2**30,
            'records': completed, 'training_only': True, 'test_evaluation': False,
            'command': shlex.join([sys.executable, *sys.argv]), 'contract_id': identifier}
        name = 'COMPLETED.json' if summary['complete'] else f'pilot_{limit}_summary.json'
        atomic_json(output/name, summary)
        append(args.root/'experiments.jsonl', {'trial_id': 'rgb_foreground_targets',
            'artifact_path': str(output/name), 'wall_seconds': summary['wall_seconds'],
            'decision': 'training_targets_only_not_har_improvement'})
        print(json.dumps({key: value for key, value in summary.items() if key != 'records'}, indent=2))


if __name__ == '__main__':
    main()
