"""Export CPU-only comparison videos from the completed appearance checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json, load_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data_preprocessing/scripts'))
from run_penn_action_mesh_demo import _encode_webm


def preview_clips(root):
    clips = {}
    for path in sorted(root.glob('benchmark/*/*/*/gray/predictions.jsonl')):
        for line in path.read_text().splitlines(keepends=True):
            if not line.endswith('\n'):
                break
            record = json.loads(line)
            if not record.get('video'):
                continue
            name = record['sequence_id']
            if name in clips and clips[name]['action'] != record['action']:
                raise ValueError(f'Conflicting preview label: {name}')
            clips.setdefault(name, {'id': name, 'action': record['action']})
    if not clips:
        raise ValueError('No existing benchmark preview clips to render')
    return list(clips.values())


def load_final_appearance(config):
    root = Path(config['output_root'])
    checkpoint = root / 'runs/pilot/final.ckpt'
    completed = json.loads((root / 'runs/pilot/COMPLETED.json').read_text())
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    step = payload['global_step']
    if step != config['training']['max_steps'] or step != completed['steps']:
        raise ValueError('Display checkpoint is not the completed final training step')
    if payload['hyper_parameters']['contract_id'] != completed['contract_id']:
        raise ValueError('Final checkpoint does not match the completed pilot')
    trained = payload['hyper_parameters']['config']
    if any(trained[key] != config[key] for key in ('appearance', 'render', 'model')):
        raise ValueError('Display settings differ from the trained checkpoint')
    with np.load(root / 'topology.npz') as topology:
        model = StaticMeshAppearance(topology['vertices'], topology['faces'], **config['appearance'])
    model.load_state_dict({key.removeprefix('appearance.'): value for key, value in payload['state_dict'].items()}, strict=True)
    model.eval()
    return model, {'checkpoint': str(checkpoint), 'checkpoint_sha256': file_hash(checkpoint),
                   'step': step, 'selection': 'final_training_checkpoint'}


def export(config):
    torch.set_num_threads(2)
    root = Path(config['output_root'])
    model, checkpoint = load_final_appearance(config)
    clips = preview_clips(root)
    contract = {**checkpoint, 'render_sha256': file_hash(root / 'raster_contract.json'),
                'clips': clips, 'fps': 3.0, 'device': 'cpu', 'inference_performed': False}
    output = root / 'preview' / checkpoint['checkpoint_sha256'][:12]
    immutable_json(output / 'display_contract.json', contract)
    with torch.inference_mode():
        colors = {'gray': model.gray.expand(len(model.coordinates), 3), 'learned': model()}
        media = []
        for number, clip in enumerate(clips, 1):
            name = clip['id']
            raster = root / 'raster' / f'{name}.npz'
            marker = json.loads(raster.with_suffix('.json').read_text())
            if file_hash(raster) != marker['sha256']:
                raise ValueError(f'Raster cache checksum mismatch: {name}')
            with np.load(raster, allow_pickle=False) as cache:
                arrays = {key: torch.from_numpy(cache[key].copy()) for key in cache.files}
            for condition, color in colors.items():
                folder = output / condition / name
                folder.mkdir(parents=True, exist_ok=True)
                video = folder / 'video.webm'
                metadata_path = folder / 'display.json'
                provenance = {'raster_sha256': marker['sha256'], **checkpoint, 'condition': condition}
                if metadata_path.exists():
                    metadata = json.loads(metadata_path.read_text())
                    if metadata['provenance'] != provenance or file_hash(video) != metadata['video_sha256']:
                        raise ValueError(f'Display video checksum or provenance mismatch: {name}/{condition}')
                else:
                    images = render_colors(color, arrays).permute(0, 2, 3, 1).mul(255).round().byte().numpy()
                    pngs = []
                    for index, image in enumerate(images):
                        png = folder / f'{index:02d}.png'
                        Image.fromarray(image).save(png)
                        pngs.append(png)
                    temporary = folder / 'video.part.webm'
                    _encode_webm(pngs, temporary, fps=contract['fps'])
                    temporary.replace(video)
                    metadata = {'provenance': provenance, 'video_sha256': file_hash(video), 'frames': len(pngs)}
                    atomic_json(metadata_path, metadata)
                media.append({**clip, 'condition': condition, 'video': str(video.relative_to(root)),
                              'video_sha256': metadata['video_sha256'], 'frames': metadata['frames'],
                              'step': checkpoint['step'] if condition == 'learned' else None,
                              'prediction': None, 'inference_performed': False})
            print(f'Final-step display videos {number}/{len(clips)}: {name}', flush=True)
    display = {**checkpoint, 'clips': len(clips), 'media': media, 'inference_performed': False}
    atomic_json(root / 'display_media.json', display)
    return display


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    args = parser.parse_args()
    export(load_config(args.config))
