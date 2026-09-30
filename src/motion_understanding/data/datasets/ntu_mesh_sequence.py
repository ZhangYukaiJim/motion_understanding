"""Read immutable sparse surface caches without pose inference in data workers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from motion_understanding.utils.mesh_experiment import file_hash, fingerprint


class NTUMeshSequenceDataset(Dataset):
    def __init__(self, root, split='train', limit=0):
        self.root = Path(root)
        manifest = json.loads((self.root / 'manifests' / f'{split}.json').read_text())
        self.labels = manifest['action_labels']
        self.records = manifest['clips'][:limit] if limit else manifest['clips']
        contract_id = fingerprint(json.loads((self.root / 'raster_contract.json').read_text()))
        if len({r['id'] for r in self.records}) != len(self.records):
            raise ValueError('Duplicate dataset clip IDs')
        for record in self.records:
            marker = self.root / 'raster' / f'{record["id"]}.json'
            if not marker.exists():
                raise FileNotFoundError(f'Missing completed raster cache: {record["id"]}')
            meta = json.loads(marker.read_text())
            if meta['contract_id'] != contract_id or meta['sha256'] != file_hash(marker.with_suffix('.npz')):
                raise ValueError(f'Raster provenance mismatch: {record["id"]}')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with np.load(self.root / 'raster' / f'{record["id"]}.npz', allow_pickle=False) as data:
            cache = {key: torch.from_numpy(data[key].copy()) for key in data.files}
        return {'record': record, 'cache': cache}


def single_clip_collate(batch):
    if len(batch) != 1:
        raise ValueError('Appearance v1 uses microbatch one')
    return batch[0]
