"""Bounded, training-only appearance capacity diagnostics with exact microbatch means."""
import random
from pathlib import Path
import time

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
import numpy as np
import torch

from motion_understanding.models.diagnostic_mesh_colors import PerClipSurfaceColors, PerClipVertexColors
from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json


class OptimizerBoundaryCheckpoint(ModelCheckpoint):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not pl_module.window:
            super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)


class MeshOverfitModule(L.LightningModule):
    def __init__(self, vertices, faces, host, labels, clip_ids, config, kind, contract_id, run_root, deadline=float('inf')):
        super().__init__()
        if kind not in ('per_clip', 'per_vertex', 'shared'):
            raise ValueError('Unknown diagnostic color control')
        if kind == 'per_clip':
            self.appearance = PerClipSurfaceColors(vertices, len(clip_ids), config['appearance']['gray'],
                                                   config['training']['grid_bins'])
        elif kind == 'per_vertex':
            self.appearance = PerClipVertexColors(vertices, len(clip_ids), config['appearance']['gray'])
        else:
            self.appearance = StaticMeshAppearance(vertices, faces, **config['appearance'])
        self.host, self.labels, self.kind = host, labels, kind
        self.config, self.contract_id, self.run_root = config, contract_id, Path(run_root)
        self.clip_indices = {name: i for i, name in enumerate(clip_ids)}
        self.deadline = deadline
        self.window = []
        self.save_hyperparameters('config', 'kind', 'labels', 'clip_ids', 'contract_id')

    def colors(self, clip_id):
        return self.appearance(self.clip_indices[clip_id]) if self.kind in ('per_clip', 'per_vertex') else self.appearance()

    def training_step(self, batch, batch_idx):
        if time.monotonic() >= self.deadline:
            raise TimeoutError('Authorized diagnostic wall-time cap reached')
        colors = self.colors(batch['record']['id'])
        images = render_colors(colors, batch['cache'])
        loss = self.host.loss(images, batch['record']['action'], self.labels)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite diagnostic loss')
        self.window.append(float(loss.detach()))
        return loss

    def on_before_optimizer_step(self, optimizer):
        grads = [p.grad for p in self.appearance.parameters() if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError('Missing or nonfinite color gradient')
        self.host.assert_frozen()
        norm = float(torch.stack([g.float().norm() for g in grads]).norm())
        self.last_metrics = {'action_loss_microbatch_mean': sum(self.window) / len(self.window),
                             'contributing_microbatches': len(self.window), 'gradient_norm': norm}
        self.log_dict(self.last_metrics, on_step=True, on_epoch=False, batch_size=len(self.window))
        self.window.clear()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if hasattr(self, 'last_metrics'):
            atomic_json(self.run_root / 'status.json', {'state': 'training', 'optimizer_step': self.global_step,
                        'microbatch': batch_idx, 'metrics': self.last_metrics})

    def configure_optimizers(self):
        return torch.optim.AdamW(self.appearance.parameters(), lr=self.config['training']['learning_rate'], weight_decay=0)

    def on_save_checkpoint(self, checkpoint):
        state = np.random.get_state()
        checkpoint['diagnostic_rng'] = {'python': random.getstate(), 'numpy': (state[0], state[1].tolist(), *state[2:]),
                                       'torch': torch.get_rng_state(),
                                       'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        if self.window:
            raise RuntimeError('Checkpoints must be saved at complete accumulation boundaries')
        if any(not name.startswith('appearance.') for name in checkpoint['state_dict']):
            raise RuntimeError('Frozen VLM weights entered diagnostic checkpoint')

    def on_load_checkpoint(self, checkpoint):
        if checkpoint['hyper_parameters']['contract_id'] != self.contract_id:
            raise ValueError('Diagnostic source/config/data changed; cannot resume')
        state = checkpoint['diagnostic_rng']
        random.setstate(state['python'])
        numpy = state['numpy']
        np.random.set_state((numpy[0], np.asarray(numpy[1], np.uint32), *numpy[2:]))
        torch.set_rng_state(state['torch'].cpu())
        if state['cuda']:
            torch.cuda.set_rng_state_all(state['cuda'])
