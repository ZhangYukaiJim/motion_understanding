"""CPU inspection sheets for frozen training-only handcrafted appearance fixtures."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from motion_understanding.rendering.dynamic_mesh import render_instance_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import load_manifest
from run_mesh_phase2_instances import InstanceInputs, appearance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = json.loads((args.root/'config.json').read_text())
    manifest_path, manifest = load_manifest(args.root, 'tiny')
    source = InstanceInputs(args.root, manifest)
    folder = args.root/'phase2/inspection_v1'
    if folder.exists():
        raise RuntimeError('Preserve rendered inspection; use a new version')
    scale = json.loads((args.root/'motion_features_v1/speed_normalization.json').read_text())['scale_m_per_second']
    immutable_json(folder/'contract.json', {'manifest_sha256': file_hash(manifest_path), 'training_only': True,
        'inputs': source.hashes, 'provenance': code_provenance(), 'frames': [0, 3, 7, 11],
        'scope': 'inspection artifacts only; original v1 demo is unchanged'})
    with np.load(Path(config['baseline_root'])/'topology.npz') as topology:
        vertices = topology['vertices'].copy()
    gray = torch.tensor(config['appearance']['gray']).expand(len(vertices), 3)
    tables = {'gray': gray}
    conditions = ['gray', 'anatomical_bands', 'left_right', 'speed', 'temporal_hue']
    records = []
    for row in manifest['clips']:
        features, cache = source.load(row['id'], 'cpu')
        image = Image.new('RGB', (4*576, len(conditions)*344), '#181818')
        draw = ImageDraw.Draw(image)
        for i, name in enumerate(conditions):
            colors = appearance(name, tables, vertices, features, scale)
            output = render_instance_colors(colors, cache)
            pixels = (output[[0, 3, 7, 11]].permute(0, 2, 3, 1).clamp(0, 1)*255).round().byte().numpy()
            draw.text((8, i*344+5), name, fill='white')
            for j, frame in enumerate(pixels):
                image.paste(Image.fromarray(frame), (j*576, i*344+24))
        path = folder/f'{row["id"]}.jpg'
        image.save(path, quality=92)
        records.append({'id': row['id'], 'action': row['action'], 'path': str(path), 'sha256': file_hash(path)})
    atomic_json(folder/'summary.json', {'complete': True, 'clips': records, 'conditions': conditions})
    print('Rendered', len(records), 'training-only inspection sheets:', folder)


if __name__ == '__main__':
    main()
