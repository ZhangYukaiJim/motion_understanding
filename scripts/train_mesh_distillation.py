"""Bounded objective-only static mesh appearance comparison on the seen train split."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import lightning as L
from lightning.pytorch.loggers import CSVLogger
import numpy as np
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from motion_understanding.lightning.mesh_distillation_module import MeshDistillationModule
from motion_understanding.lightning.mesh_overfit_module import OptimizerBoundaryCheckpoint
from motion_understanding.models.frozen_qwen_action import FrozenQwenAction, action_prompt
from motion_understanding.models.qwen_foreground_features import QwenForegroundFeatures
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from prepare_mesh_rgb_targets import training_manifest, validate_target, validate_target_contract
from run_mesh_accuracy import ReadOnlyRasters, append
from run_mesh_appearance_demo import demo_gpu_lease


SOURCES = ('scripts/train_mesh_distillation.py', 'scripts/prepare_mesh_rgb_targets.py',
    'src/motion_understanding/lightning/mesh_distillation_module.py',
    'src/motion_understanding/lightning/mesh_overfit_module.py',
    'src/motion_understanding/data/mesh_rgb_teacher.py',
    'src/motion_understanding/models/qwen_foreground_features.py',
    'src/motion_understanding/models/frozen_qwen_action.py',
    'src/motion_understanding/models/mesh_appearance.py',
    'src/motion_understanding/rendering/fixed_mesh.py')


def balanced_order(manifest, seed):
    """Every 48 consecutive training samples covers all 48 classes once."""
    random = np.random.default_rng(seed)
    groups = []
    for label in manifest['action_labels']:
        group = [row for row in manifest['clips'] if row['action'] == label]
        if not group:
            raise ValueError('Missing training class')
        groups.append([group[i] for i in random.permutation(len(group))])
    if len({len(group) for group in groups}) != 1:
        raise ValueError('Controlled training requires equal per-class clip counts')
    order = [groups[j][i] for i in range(len(groups[0])) for j in random.permutation(len(groups))]
    return {**manifest, 'clips': order, 'traversal_seed': seed,
            'traversal': 'fixed seeded round-robin class-balanced order, repeated each epoch'}


class DistillationData(ReadOnlyRasters):
    def __init__(self, baseline, manifest, targets=None):
        super().__init__(baseline, manifest)
        self.targets = targets
        if targets is not None:
            signature = json.loads((targets/'contract.json').read_text())['signature']
            identifier = fingerprint(signature)
            for row in manifest['clips']:
                clip = self.root/'poses'/row['id']/'clip.json'
                validate_target(targets/'targets'/f'{row["id"]}.npz', identifier,
                    file_hash(clip), file_hash(row['rgb_path']), file_hash(self.root/'raster'/f'{row["id"]}.npz'))

    def __getitem__(self, index):
        batch = super().__getitem__(index)
        if self.targets is not None:
            with np.load(self.targets/'targets'/f'{batch["record"]["id"]}.npz', allow_pickle=False) as arrays:
                batch['teacher'] = {name: torch.from_numpy(arrays[name].copy()) for name in ('embedding', 'valid', 'grid')}
        return batch


def one_clip(batch):
    if len(batch) != 1:
        raise ValueError('Appearance training uses one clip per microbatch')
    return batch[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, choices=[0, 1], required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    parser.add_argument('--stage', choices=['pilot', 'train'], required=True)
    parser.add_argument('--objective', choices=['nll', 'feature', 'combined'], required=True)
    parser.add_argument('--feature-weight', type=float, default=1.)
    parser.add_argument('--seed', type=int, choices=[0, 1], default=0)
    parser.add_argument('--wall-minutes', type=float, default=45)
    args = parser.parse_args()
    if not 0 < args.wall_minutes <= 90 or not 0 < args.feature_weight <= 10:
        parser.error('Invalid bounded training time or feature weight')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    base = json.loads((args.root/'config.json').read_text())
    path, manifest = training_manifest(args.root, base)
    if args.stage == 'pilot':
        manifest = {**manifest, 'clips': manifest['clips'][:20], 'timing_only': True}
    else:
        manifest = balanced_order(manifest, args.seed)
    steps = 10 if args.stage == 'pilot' else 200
    targets = args.root/'phase4/targets_rgb_foreground_v1' if args.objective != 'nll' else None
    if targets is not None:
        validate_target_contract(args.root, base)
        if args.stage == 'train' and not json.loads((targets/'COMPLETED.json').read_text())['complete']:
            raise ValueError('Full feature training requires completed training-only RGB targets')
    settings = {'learning_rate': .001, 'accumulation': 4, 'max_grad_norm': 1.,
                'feature_weight': 0. if args.objective == 'nll' else args.feature_weight,
                'smoothness_weight': .001, 'gray_weight': .0001, 'max_steps': steps}
    config = {**base, 'seed': args.seed, 'objective': args.objective, 'training': settings}
    folder = args.root/'phase4'/f'static_{args.objective}_{args.stage}_seed{args.seed}_v1'
    provenance = code_provenance()
    signature = {'config': config, 'original_train_sha256': file_hash(path), 'training_manifest': manifest,
        'source_sha256': {name: provenance['source_sha256'][name] for name in SOURCES},
        'targets_contract_sha256': file_hash(targets/'contract.json') if targets else None,
        'topology_sha256': file_hash(Path(base['baseline_root'])/'topology.npz'),
        'prompt': action_prompt(manifest['action_labels']), 'evaluation_prompt': direct_prompt(manifest['action_labels']),
        'steps': steps, 'training_only': True, 'privileged_rgb': targets is not None,
        'seed': args.seed, 'automatic_skeletonllm_resume': False}
    contract_path = folder/'contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text())['signature'] != signature:
        raise ValueError('Training source/config/data changed; use a new trial version')
    if not contract_path.exists():
        immutable_json(contract_path, {'signature': signature, 'provenance': provenance,
            'command': shlex.join([sys.executable, *sys.argv]), 'authorized_gpu': args.gpu})
    if (folder/'COMPLETED.json').exists():
        print('Already complete:', folder)
        return
    data = DistillationData(base['baseline_root'], manifest, targets)
    started = time.monotonic()
    with demo_gpu_lease({**base, 'physical_gpu': args.gpu}, args.allow_gpu_pid,
                        minimum_free_gib=6 if args.objective == 'feature' else 22):
        L.seed_everything(args.seed, workers=True)
        if args.objective == 'feature':
            host = feature_host = QwenForegroundFeatures(base['model'])
        else:
            host = FrozenQwenAction(base['model'])
            feature_host = QwenForegroundFeatures.from_host(host) if targets else None
        with np.load(Path(base['baseline_root'])/'topology.npz') as geometry:
            module = MeshDistillationModule(geometry['vertices'], geometry['faces'], host, feature_host,
                manifest['action_labels'], [row['id'] for row in manifest['clips']], config,
                fingerprint(signature), folder, started+args.wall_minutes*60)
        loader = StatefulDataLoader(data, batch_size=1, shuffle=False, num_workers=0, collate_fn=one_clip)
        callback = OptimizerBoundaryCheckpoint(dirpath=folder/'checkpoints', filename='step-{step}',
            every_n_train_steps=25, save_top_k=2, monitor='step', mode='max', save_last=True)
        trainer = L.Trainer(accelerator='gpu', devices=[0], precision='32-true', max_steps=steps,
            max_epochs=-1, accumulate_grad_batches=4, gradient_clip_val=1.,
            callbacks=[callback], logger=CSVLogger(folder, name='metrics'), log_every_n_steps=1,
            num_sanity_val_steps=0, enable_progress_bar=False, enable_model_summary=False,
            inference_mode=False, limit_val_batches=0)
        last = folder/'checkpoints/last.ckpt'
        torch.cuda.reset_peak_memory_stats()
        trainer.fit(module, loader, ckpt_path=str(last) if last.exists() else None)
        checkpoint = folder/'final.ckpt'
        trainer.save_checkpoint(checkpoint)
        summary = {'complete': True, 'objective': args.objective, 'steps': trainer.global_step,
            'seed': args.seed, 'checkpoint_sha256': file_hash(checkpoint),
            'wall_seconds': time.monotonic()-started, 'peak_memory_gib': torch.cuda.max_memory_allocated()/2**30,
            'trainable_parameters': sum(parameter.numel() for parameter in module.appearance.parameters()),
            'last_metrics': module.last_metrics, 'training_only': True, 'timing_only': args.stage == 'pilot',
            'test_evaluation': False, 'automatic_skeletonllm_resume': False}
        atomic_json(folder/'COMPLETED.json', summary)
        append(args.root/'experiments.jsonl', {'trial_id': folder.name, 'artifact_path': str(folder),
            **summary, 'decision': 'evaluate_matched_direct_before_promotion'})
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
