"""GPU-isolated Qwen backward smoke tests and static mesh appearance training."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, gpu_lease, immutable_json, load_config

ROOT = Path(__file__).resolve().parents[1]


def smoke(config):
    import torch
    from motion_understanding.models.frozen_qwen_action import FrozenQwenAction
    root = Path(config['output_root'])
    labels = json.loads((root / 'manifests/train.json').read_text())['action_labels']
    host = FrozenQwenAction(config['model'])
    results = []
    for count in (1, config['data']['frames']):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        pixels = torch.rand(count, 3, config['render']['height'], config['render']['width'], device='cuda:0', requires_grad=True)
        started = time.monotonic()
        loss = host.loss(pixels, labels[0], labels)
        loss.backward()
        torch.cuda.synchronize()
        if pixels.grad is None or not torch.isfinite(pixels.grad).all() or pixels.grad.norm() == 0:
            raise RuntimeError('Qwen smoke did not produce finite nonzero pixel gradients')
        host.assert_frozen()
        result = {'frames': count, 'loss': loss.item(), 'gradient_norm': pixels.grad.norm().item(),
                  'seconds': time.monotonic() - started, 'peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'checkpoint_layers': len(host.checkpoint_layers)}
        results.append(result)
        print(json.dumps(result), flush=True)
        del loss, pixels
    atomic_json(root / f'smoke_{config["model"]["precision"]}.json',
                {'state': 'complete', 'model': config['model'], 'render': config['render'], 'results': results})


def train(config, warmup=False, resume=True):
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    import numpy as np
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader as DataLoader
    from motion_understanding.data.datasets.ntu_mesh_sequence import NTUMeshSequenceDataset, single_clip_collate
    from motion_understanding.models.frozen_qwen_action import FrozenQwenAction
    from motion_understanding.lightning.mesh_appearance_module import MeshAppearanceModule
    root = Path(config['output_root'])
    smoke_path = root / f'smoke_{config["model"]["precision"]}.json'
    smoke_result = json.loads(smoke_path.read_text())
    if smoke_result['model'] != config['model'] or smoke_result['render'] != config['render']:
        raise ValueError('Model/render settings differ from the verified Qwen smoke test')
    L.seed_everything(config['seed'], workers=True)
    training = NTUMeshSequenceDataset(root, 'train', limit=32 if warmup else 0)
    validation = None if warmup else NTUMeshSequenceDataset(root, 'val')
    contract = {'config': config, 'warmup': warmup, 'topology_sha256': file_hash(root / 'topology.npz'),
                'train_sha256': file_hash(root / 'manifests/train.json'),
                'val_sha256': file_hash(root / 'manifests/val.json'),
                'raster_sha256': file_hash(root / 'raster_contract.json'),
                'code_sha256': {name: file_hash(ROOT / name) for name in (
                    'scripts/train_mesh_appearance.py',
                    'src/motion_understanding/models/mesh_appearance.py',
                    'src/motion_understanding/models/frozen_qwen_action.py',
                    'src/motion_understanding/rendering/fixed_mesh.py',
                    'src/motion_understanding/data/datasets/ntu_mesh_sequence.py',
                    'src/motion_understanding/lightning/mesh_appearance_module.py')}}
    run_root = root / 'runs' / ('warmup' if warmup else 'pilot')
    immutable_json(run_root / 'contract.json', contract)
    if (run_root / 'COMPLETED.json').exists():
        print(f'Already complete: {run_root}', flush=True)
        return
    host = FrozenQwenAction(config['model'])
    with np.load(root / 'topology.npz') as topology:
        module = MeshAppearanceModule(topology['vertices'], topology['faces'], host, training.labels,
                                      config, fingerprint(contract), run_root)
    settings = config['training']
    loader = lambda dataset: DataLoader(dataset, batch_size=1, shuffle=False, num_workers=settings['workers'],
        collate_fn=single_clip_collate, persistent_workers=settings['workers'] > 0, pin_memory=True)
    callbacks = [ModelCheckpoint(dirpath=run_root / 'checkpoints', filename='step-{step}',
        every_n_train_steps=settings['save_every'], save_top_k=2, monitor='step', mode='max', save_last=True)]
    if not warmup:
        callbacks.append(ModelCheckpoint(dirpath=run_root / 'best', filename='best-{step}',
            monitor='val/accuracy', mode='max', save_top_k=1, auto_insert_metric_name=False))
    trainer = L.Trainer(accelerator='gpu', devices=[0], precision='32-true', max_steps=100 if warmup else settings['max_steps'],
        max_epochs=-1, accumulate_grad_batches=settings['accumulation'], gradient_clip_val=settings['max_grad_norm'],
        callbacks=callbacks, logger=CSVLogger(run_root, name='metrics'), log_every_n_steps=1,
        num_sanity_val_steps=0, enable_progress_bar=False, inference_mode=False,
        val_check_interval=settings['validate_every'] * settings['accumulation'], check_val_every_n_epoch=None,
        enable_model_summary=False)
    last = run_root / 'checkpoints/last.ckpt'
    trainer.fit(module, loader(training), loader(validation) if validation is not None else None,
                ckpt_path=str(last) if resume and last.exists() else None)
    final = run_root / 'final.ckpt'
    trainer.save_checkpoint(final)
    atomic_json(run_root / 'COMPLETED.json', {'steps': trainer.global_step, 'checkpoint': str(final),
                'sha256': file_hash(final), 'warmup': warmup, 'contract_id': fingerprint(contract)})
    atomic_json(run_root / 'status.json', {'state': 'complete', 'steps': trainer.global_step})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--stage', choices=['smoke', 'warmup', 'train'], required=True)
    parser.add_argument('--precision', choices=['bf16', 'nf4'])
    args = parser.parse_args()
    config = load_config(args.config)
    if args.precision:
        config['model']['precision'] = args.precision
    os.environ['CUDA_VISIBLE_DEVICES'] = str(config['physical_gpu'])
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    try:
        with gpu_lease(config):
            if args.stage == 'smoke':
                smoke(config)
            else:
                train(config, warmup=args.stage == 'warmup')
    except Exception as exc:
        atomic_json(Path(config['output_root']) / f'{args.stage}_{config["model"]["precision"]}_error.json',
                    {'error': str(exc), 'type': type(exc).__name__})
        raise


if __name__ == '__main__':
    main()
