"""Export a real cached training sequence for renderer inspection, without a VLM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import load_config

ROOT = Path(__file__).resolve().parents[1]


def preview(config, checkpoint=None):
    root = Path(config['output_root'])
    row = json.loads((root / 'manifests/train.json').read_text())['clips'][0]
    with np.load(root / 'topology.npz') as topology:
        model = StaticMeshAppearance(topology['vertices'], topology['faces'], **config['appearance'])
    if checkpoint:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
        model.load_state_dict({key.removeprefix('appearance.'): value for key, value in state.items()}, strict=True)
    with np.load(root / 'raster' / f'{row["id"]}.npz') as cache:
        tensors = {key: torch.from_numpy(cache[key].copy()) for key in cache.files}
    with torch.no_grad():
        images = render_colors(model(), tensors).permute(0, 2, 3, 1).mul(255).round().byte().numpy()
    h, w = images.shape[1:3]
    sheet = Image.new('RGB', (w * 2, (h + 24) * 2), 'white')
    draw = ImageDraw.Draw(sheet)
    for j, index in enumerate((0, 3, 7, 11)):
        x, y = j % 2 * w, j // 2 * (h + 24)
        sheet.paste(Image.fromarray(images[index]), (x, y + 24))
        draw.text((x + 8, y + 4), f'{row["action"]} | frame {index + 1}', fill='black')
    folder = root / 'inspection'
    folder.mkdir(exist_ok=True)
    path = folder / ('learned.png' if checkpoint else 'initial_gray.png')
    sheet.save(path)
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    preview(load_config(args.config), args.checkpoint)
