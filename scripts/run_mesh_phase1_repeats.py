"""Versioned Phase 1 seed repeats with fixed-set curves and complete control evaluation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import lightning as L
from lightning.pytorch.loggers import CSVLogger
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from mesh_phase1_measurements import measure, TrainingProbe
from motion_understanding.data.datasets.ntu_mesh_sequence import single_clip_collate
from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule, OptimizerBoundaryCheckpoint
from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.models.frozen_qwen_action import action_prompt
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import ReadOnlyRasters, controls, load_manifest, append
from run_mesh_appearance_demo import demo_gpu_lease


def experiment(args):
    config = json.loads((args.root / 'config.json').read_text())
    config = {**config, 'physical_gpu': args.gpu}
    manifest_path, manifest = load_manifest(args.root, 'tiny')
    folder = args.root / 'phase1' / f'{args.kind}_seed{args.seed}_steps{args.steps}_curves_v2'
    if folder.exists():
        raise RuntimeError('Use a new trial version rather than overwrite an existing trial')
    if args.steps not in (200, 500) or args.seed not in (0, 1):
        raise ValueError('Only the predeclared steps and seeds are supported')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    L.seed_everything(args.seed, workers=True)
    dataset = ReadOnlyRasters(config['baseline_root'], manifest)
    # Gray-initialized lookup tables have no random weights. Seed controls their
    # fixed training order; checkpointed StatefulDataLoader preserves that order.
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed)).tolist()
    contract = {'config': config, 'kind': args.kind, 'seed': args.seed, 'steps': args.steps,
                'manifest_sha256': file_hash(manifest_path), 'training_order': order,
                'training_prompt': action_prompt(manifest['action_labels']),
                'direct_prompt': direct_prompt(manifest['action_labels']), 'provenance': code_provenance(),
                'command': shlex.join([sys.executable, *sys.argv]), 'training_only': True,
                'deadline_minutes': args.wall_minutes, 'automatic_skeletonllm_resume': False,
                'seed_effect': 'fixed seeded traversal; shared MLP also uses seeded hidden initialization'}
    immutable_json(folder / 'contract.json', contract)
    deadline = time.monotonic() + args.wall_minutes * 60
    with demo_gpu_lease(config, args.allow_gpu_pid):
        tables, metadata, vertices, faces = controls(config)
        host = QwenCandidateAction(config['model'])
        L.seed_everything(args.seed, workers=True)
        module = MeshOverfitModule(vertices, faces, host, manifest['action_labels'],
                                  [r['id'] for r in manifest['clips']], config, args.kind,
                                  fingerprint(contract), folder, deadline)
        loader = StatefulDataLoader(torch.utils.data.Subset(dataset, order), batch_size=1, shuffle=False,
                                    num_workers=0, collate_fn=single_clip_collate)
        controls_summary = measure(host, dataset, manifest['action_labels'],
                                  {name: lambda row, table=table: table for name, table in tables.items()},
                                  folder / 'controls', tables['gray'], candidates=True, raw_generation=True,
                                  previews=True, deadline=deadline)
        probe = TrainingProbe(dataset, folder / 'curves', deadline=deadline)
        checkpoint = OptimizerBoundaryCheckpoint(dirpath=folder / 'checkpoints', every_n_train_steps=25,
                                                  save_last=True, save_top_k=-1)
        trainer = L.Trainer(accelerator='gpu', devices=[0], precision='32-true', max_steps=args.steps,
                            max_epochs=-1, accumulate_grad_batches=config['training']['accumulation'],
                            gradient_clip_val=1.0, callbacks=[checkpoint, probe],
                            logger=CSVLogger(folder, name='metrics'), log_every_n_steps=1,
                            enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        trainer.fit(module, loader)
        trainer.save_checkpoint(folder / 'final.ckpt')
        module.appearance.eval()
        final = measure(host, dataset, manifest['action_labels'],
                        {'gray': lambda row: tables['gray'], 'learned': lambda row: module.colors(row['id'])},
                        folder / 'final_measurements', tables['gray'], candidates=True, raw_generation=True,
                        previews=True, deadline=deadline)
        result = {'trial_id': folder.name, 'steps': trainer.global_step, 'seed': args.seed,
                  'kind': args.kind, 'training_only': True, 'controls': controls_summary, 'final': final,
                  'wall_seconds_train_eval': time.monotonic() - started,
                  'peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'checkpoint_sha256': file_hash(folder / 'final.ckpt'),
                  'trainable_parameters': sum(p.numel() for p in module.appearance.parameters()),
                  'parent_controls': metadata, 'decision': 'inspect_tiny_training_evidence_not_generalization'}
        atomic_json(folder / 'COMPLETED.json', result)
        append(args.root / 'experiments.jsonl', result)
        host.assert_frozen()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    parser.add_argument('--kind', choices=['per_clip', 'shared'], required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--wall-minutes', type=float, default=60)
    args = parser.parse_args()
    if not 0 < args.wall_minutes <= 120:
        raise ValueError('Phase 1 trial budget must be at most two hours')
    experiment(args)


if __name__ == '__main__':
    main()
