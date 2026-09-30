from __future__ import annotations

import copy
import json
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
import numpy as np
import pytest
import torch

from motion_understanding.lightning.mesh_appearance_module import MeshAppearanceModule
from motion_understanding.data.datasets.ntu_mesh_sequence import single_clip_collate


class FakeQwen:
    def loss(self, images, label, labels):
        target = .2 if label == labels[0] else .6
        return (images - target).square().mean()

    def assert_frozen(self):
        pass

    def generate(self, images, prompt):
        return 'a'


class TinyDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 7

    def __getitem__(self, index):
        cache = {'vertex_ids': torch.tensor([[0, 1, 2]]), 'weights': torch.tensor([[.2, .3, .5]]),
                 'shade': torch.tensor([.8]), 'pixel_indices': torch.tensor([0]),
                 'shape': torch.tensor([1, 2, 2]), 'supersample': torch.tensor(1)}
        return {'cache': cache, 'record': {'id': str(index), 'action': 'a' if index % 2 else 'b'}}


def model(root):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    cfg = {'appearance': {'hidden_dim': 8}, 'training': {'learning_rate': .01, 'smoothness_weight': .001, 'gray_weight': .0001}}
    return MeshAppearanceModule(vertices, [[0, 1, 2]], FakeQwen(), ['a', 'b'], cfg, 'fixture', root)


def test_frozen_host_is_not_in_checkpoint(tmp_path):
    module = model(tmp_path)
    state = module.state_dict()
    assert state and all(key.startswith('appearance.') for key in state)
    marker = {'state_dict': state}
    module.on_save_checkpoint(marker)
    module.on_load_checkpoint(marker)
    marker['appearance_contract_id'] = 'other'
    with pytest.raises(ValueError, match='different'):
        module.on_load_checkpoint(marker)


def test_stateful_lightning_resume_matches_uninterrupted_training(tmp_path):
    torchdata = pytest.importorskip('torchdata.stateful_dataloader')
    def fit(root, steps, checkpoint=None):
        L.seed_everything(123, workers=True)
        module = model(root)
        callback = ModelCheckpoint(dirpath=root / 'checkpoints', every_n_train_steps=1, save_last=True, save_top_k=-1)
        trainer = L.Trainer(accelerator='cpu', devices=1, max_steps=steps, max_epochs=-1, logger=False,
            callbacks=[callback], enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
            accumulate_grad_batches=2, limit_val_batches=0)
        loader = torchdata.StatefulDataLoader(TinyDataset(), batch_size=1, shuffle=False, num_workers=0,
                                             collate_fn=single_clip_collate)
        trainer.fit(module, loader, ckpt_path=checkpoint)
        return module.state_dict(), callback.last_model_path
    full, _ = fit(tmp_path / 'full', 6)
    _, path = fit(tmp_path / 'part', 2)
    resumed, _ = fit(tmp_path / 'part', 6, path)
    for key in full:
        torch.testing.assert_close(full[key], resumed[key], atol=1e-7, rtol=1e-6)
    assert Path(path).stat().st_size < 100_000
