"""Lightning orchestration for appearance-only action supervision."""
from __future__ import annotations

import json
import random
import numpy as np
from pathlib import Path
import time

import lightning as L
import torch

from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.models.frozen_qwen_action import action_prompt
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json


class MeshAppearanceModule(L.LightningModule):
    def __init__(self, vertices, faces, backbone, labels, config, contract_id, run_root):
        super().__init__()
        self.appearance = StaticMeshAppearance(vertices, faces, **config['appearance'])
        self.backbone = backbone
        self.labels = labels
        self.config = config
        self.contract_id = contract_id
        self.run_root = Path(run_root)
        self.started = time.monotonic()
        self.save_hyperparameters('contract_id', 'config', 'labels')

    def forward(self, cache):
        colors = self.appearance()
        return render_colors(colors, cache), colors

    def training_step(self, batch, batch_idx):
        images, colors = self(batch['cache'])
        action = self.backbone.loss(images, batch['record']['action'], self.labels)
        smooth, gray = self.appearance.regularization(colors)
        settings = self.config['training']
        loss = action + settings['smoothness_weight'] * smooth + settings['gray_weight'] * gray
        self.log_dict({'train/loss': loss, 'train/action': action, 'train/smoothness': smooth,
                       'train/gray': gray}, on_step=True, on_epoch=False, batch_size=1)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite appearance training loss')
        return loss

    def on_before_optimizer_step(self, optimizer):
        grads = [p.grad for p in self.appearance.parameters() if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError('Missing/nonfinite appearance gradients')
        norm = torch.stack([g.float().norm() for g in grads]).norm()
        if norm == 0:
            raise RuntimeError('All appearance gradients are zero')
        self.backbone.assert_frozen()
        self.log('train/gradient_norm', norm, on_step=True, batch_size=1)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        metrics = {key: float(value.detach()) for key, value in self.trainer.callback_metrics.items() if value.numel() == 1}
        atomic_json(self.run_root / 'status.json', {'state': 'training', 'step': self.global_step,
                    'batch': batch_idx, 'clip': batch['record']['id'], 'elapsed_seconds': time.monotonic() - self.started,
                    'metrics': metrics, 'peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30})

    def validation_step(self, batch, batch_idx):
        images, _ = self(batch['cache'])
        label = batch['record']['action']
        loss = self.backbone.loss(images, label, self.labels)
        prediction = self.backbone.generate(images, action_prompt(self.labels))
        correct = float(prediction.casefold().strip() == label.casefold().strip())
        self.log('val/accuracy', correct, on_epoch=True, batch_size=1)
        self.log('val/nll', loss, on_epoch=True, batch_size=1)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.appearance.parameters(), lr=self.config['training']['learning_rate'], weight_decay=0)

    def on_save_checkpoint(self, checkpoint):
        checkpoint['appearance_contract_id'] = self.contract_id
        numpy_state = np.random.get_state()
        numpy_state = (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:])
        checkpoint['appearance_rng'] = {'python': random.getstate(), 'numpy': numpy_state,
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        if any(not key.startswith('appearance.') for key in checkpoint['state_dict']):
            raise ValueError('Frozen backbone unexpectedly entered the checkpoint')

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get('appearance_contract_id') != self.contract_id:
            raise ValueError('Checkpoint belongs to a different appearance experiment')
        state = checkpoint['appearance_rng']
        random.setstate(state['python'])
        numpy_state = state['numpy']
        np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
        torch.set_rng_state(state['torch'].cpu())
        if state['cuda']:
            torch.cuda.set_rng_state_all(state['cuda'])
