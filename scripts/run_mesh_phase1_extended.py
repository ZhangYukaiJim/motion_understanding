"""Longer train-only Phase 1 runs with identical training and generation prompts."""
import argparse
import copy
from datetime import datetime, timezone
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

from mesh_phase1_measurements import measure, TrainingProbe
from motion_understanding.data.datasets.ntu_mesh_sequence import single_clip_collate
from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule, OptimizerBoundaryCheckpoint
from motion_understanding.models.frozen_qwen_action import action_prompt
from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import ReadOnlyRasters, load_manifest
from run_mesh_appearance_demo import demo_gpu_lease

ROOT = Path(__file__).resolve().parents[1]


def trial_name(kind, seed, learning_rate, steps):
    return f'{kind}_seed{seed}_lr{learning_rate:g}_steps{steps}'


def run(args):
    if not 1 <= args.steps <= 2000 or not 0 < args.learning_rate <= .01:
        raise ValueError('Extended diagnostic is bounded to 2000 steps and LR <= 0.01')
    if args.steps % args.evaluate_every:
        raise ValueError('Final step must be a fixed-set evaluation boundary')
    config = copy.deepcopy(json.loads((args.root / 'config.json').read_text()))
    config['physical_gpu'] = args.gpu
    config['training'].update(learning_rate=args.learning_rate, max_steps=args.steps,
                              evaluate_every=args.evaluate_every)
    manifest_path, manifest = load_manifest(args.root, 'tiny')
    if manifest['split'] != 'train' or len(manifest['clips']) != 16:
        raise ValueError('Expected the frozen 16-clip training-only fixture')
    folder = args.output / 'runs' / trial_name(args.kind, args.seed, args.learning_rate, args.steps)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    L.seed_everything(args.seed, workers=True)
    order = torch.randperm(len(manifest['clips']), generator=torch.Generator().manual_seed(args.seed)).tolist()
    sources = ['scripts/run_mesh_phase1_extended.py', 'scripts/mesh_phase1_measurements.py',
               'scripts/run_mesh_accuracy.py', 'src/motion_understanding/lightning/mesh_overfit_module.py',
               'src/motion_understanding/models/diagnostic_mesh_colors.py',
               'src/motion_understanding/models/frozen_qwen_action.py',
               'src/motion_understanding/models/qwen_candidate_action.py',
               'src/motion_understanding/rendering/fixed_mesh.py']
    prompt = action_prompt(manifest['action_labels'])
    contract = {'version': 1, 'config': config, 'kind': args.kind, 'seed': args.seed, 'steps': args.steps,
                'learning_rate': args.learning_rate, 'training_order': order,
                'manifest_sha256': file_hash(manifest_path), 'manifest': str(manifest_path),
                'training_prompt': prompt, 'evaluation_prompt': prompt, 'prompt_mode': 'training',
                'max_new_tokens': 32, 'initialization': 'fresh_gray', 'training_only': True,
                'automatic_skeletonllm_resume': False, 'source_sha256': {p: file_hash(ROOT / p) for p in sources}}
    if folder.exists() and not args.resume:
        raise RuntimeError('Trial already exists; use --resume after inspecting its state')
    immutable_json(folder / 'contract.json', contract)
    immutable_json(args.output / 'manifest.json', manifest)
    if (folder / 'COMPLETED.json').exists():
        return json.loads((folder / 'COMPLETED.json').read_text())
    if not (folder / 'provenance.json').exists():
        immutable_json(folder / 'provenance.json', {**code_provenance(),
            'command': shlex.join([sys.executable, *sys.argv]), 'started_utc': datetime.now(timezone.utc).isoformat()})
    started = time.monotonic()
    deadline = started + args.wall_minutes * 60
    dataset = ReadOnlyRasters(config['baseline_root'], manifest)
    # Sixteen verified raster caches fit comfortably in CPU memory. The frozen
    # order, images and accumulation are unchanged; repeated NPZ decoding is not needed.
    batches = [dataset[index] for index in range(len(dataset))]
    with demo_gpu_lease(config, []):
        with np.load(Path(config['baseline_root']) / 'topology.npz', allow_pickle=False) as topology:
            vertices, faces = topology['vertices'].copy(), topology['faces'].copy()
        host = QwenCandidateAction(config['model'])
        L.seed_everything(args.seed, workers=True)
        module = MeshOverfitModule(vertices, faces, host, manifest['action_labels'],
                                  [r['id'] for r in manifest['clips']], config, args.kind,
                                  fingerprint(contract), folder, deadline)
        gray = torch.tensor(config['appearance']['gray'], device=host.device).expand(len(vertices), 3)
        if not (folder / 'baseline/summary.json').exists():
            if (folder / 'baseline').exists():
                (folder / 'baseline').rename(folder / f'baseline_interrupted_{time.time_ns()}')
            measure(host, batches, manifest['action_labels'], {'gray': lambda row: gray},
                    folder / 'baseline', gray, prompt_mode='training', max_new_tokens=32, deadline=deadline)
        loader = StatefulDataLoader(torch.utils.data.Subset(batches, order), batch_size=1, shuffle=False,
                                    num_workers=0, collate_fn=single_clip_collate)
        probe = TrainingProbe(batches, folder / 'curves', every=args.evaluate_every,
                              deadline=deadline, prompt_mode='training')
        checkpoint = OptimizerBoundaryCheckpoint(dirpath=folder / 'checkpoints',
            every_n_train_steps=args.evaluate_every, save_last=True, save_top_k=-1)
        trainer = L.Trainer(accelerator='gpu', devices=[0], precision='32-true', max_steps=args.steps,
            max_epochs=-1, accumulate_grad_batches=config['training']['accumulation'],
            gradient_clip_val=1.0, callbacks=[checkpoint, probe], logger=CSVLogger(folder, name='metrics'),
            log_every_n_steps=1, enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
        resume = folder / 'checkpoints/last.ckpt'
        # Preserve incomplete probes instead of appending duplicate predictions.
        for directory in sorted((folder / 'curves').glob('step*')):
            if not (directory / 'summary.json').exists():
                directory.rename(folder / f'interrupted_{directory.name}_{time.time_ns()}')
        torch.cuda.reset_peak_memory_stats()
        trainer.fit(module, loader, ckpt_path=str(resume) if args.resume and resume.exists() else None)
        trainer.save_checkpoint(folder / 'final.ckpt')
        final = json.loads((folder / f'curves/step{args.steps:04d}/summary.json').read_text())
        result = {'trial_id': folder.name, 'steps': trainer.global_step, 'seed': args.seed, 'kind': args.kind,
                  'learning_rate': args.learning_rate, 'training_only': True, 'prompt_matches_training': True,
                  'final': final, 'wall_seconds_this_invocation': time.monotonic() - started,
                  'peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'checkpoint_sha256': file_hash(folder / 'final.ckpt'), 'contract_id': fingerprint(contract),
                  'automatic_skeletonllm_resume': False}
        host.assert_frozen()
        atomic_json(folder / 'COMPLETED.json', result)
        atomic_json(folder / 'status.json', {'state': 'complete', 'optimizer_step': trainer.global_step})
        print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=(0, 1), required=True)
    parser.add_argument('--kind', choices=('per_clip', 'per_vertex', 'shared'), default='per_clip')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--learning-rate', type=float, required=True)
    parser.add_argument('--evaluate-every', type=int, default=100)
    parser.add_argument('--wall-minutes', type=float, default=360)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not 0 < args.wall_minutes <= 480 or args.evaluate_every < 1:
        parser.error('Wall time must be in (0, 480] minutes and evaluation interval must be positive')
    try:
        run(args)
    except Exception as exc:
        folder = args.output / 'runs' / trial_name(args.kind, args.seed, args.learning_rate, args.steps)
        if (folder / 'contract.json').exists():
            atomic_json(folder / 'FAILURE.json', {'type': type(exc).__name__, 'error': str(exc),
                        'utc': datetime.now(timezone.utc).isoformat()})
        raise
