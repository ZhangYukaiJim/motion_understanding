"""Audit learned static colors and matched rendered pixels without loading a VLM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance


def checkpoint_paths(root: Path, config: dict) -> dict[str, Path | None]:
    return {
        'gray': None,
        'static100': Path(config['selected_checkpoint']),
        'static1000': Path(config['final_checkpoint']),
        'nll_seed0': root / 'phase4/static_nll_train_seed0_v1/final.ckpt',
        'feature_seed0': root / 'phase4/static_feature_train_seed0_v1/final.ckpt',
        'combined_seed0': root / 'phase4/static_combined_train_seed0_v1/final.ckpt',
        'combined_seed1': root / 'phase4/static_combined_train_seed1_v1/final.ckpt',
    }


def load_colors(path: Path | None, vertices, faces, appearance: dict) -> torch.Tensor:
    model = StaticMeshAppearance(vertices, faces, **appearance)
    if path is not None:
        payload = torch.load(path, map_location='cpu', weights_only=False)
        state = {key.removeprefix('appearance.'): value for key, value in payload['state_dict'].items()
                 if key.startswith('appearance.')}
        if not state:
            raise ValueError(f'No appearance state in {path}')
        model.load_state_dict(state, strict=True)
    model.eval()
    with torch.no_grad():
        return model.gray.expand(len(model.coordinates), 3).clone() if path is None else model()


def color_statistics(colors: torch.Tensor, gray: torch.Tensor) -> dict:
    residual = colors.float() - gray.float()
    return {
        'rgb_mean': colors.float().mean(0).tolist(),
        'rgb_min': colors.float().min(0).values.tolist(),
        'rgb_max': colors.float().max(0).values.tolist(),
        'spatial_rgb_std': colors.float().std(0).tolist(),
        'gray_residual_rms': float(residual.square().mean().sqrt()),
        'gray_residual_max_abs': float(residual.abs().max()),
    }


def contact_sheet(images: torch.Tensor, title: str, output: Path):
    indices = torch.linspace(0, len(images) - 1, 4).round().long().tolist()
    frames = images[indices].detach().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).numpy()
    height, width = frames.shape[1:3]
    canvas = Image.new('RGB', (width * 2, height * 2 + 24), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill='black')
    for index, frame in enumerate(frames):
        canvas.paste(Image.fromarray(frame), ((index % 2) * width, 24 + (index // 2) * height))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def audit(root: Path):
    config = json.loads((root / 'config.json').read_text())
    baseline = Path(config['baseline_root'])
    manifest_path = root / 'manifests/val.json'
    manifest = json.loads(manifest_path.read_text())
    row = manifest['clips'][0]
    raster_path = baseline / 'raster' / f'{row["id"]}.npz'
    with np.load(baseline / 'topology.npz') as topology:
        vertices, faces = topology['vertices'].copy(), topology['faces'].copy()
    with np.load(raster_path, allow_pickle=False) as arrays:
        cache = {key: torch.from_numpy(arrays[key].copy()) for key in arrays.files}

    paths = checkpoint_paths(root, config)
    for path in paths.values():
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    output = root / 'phase4/appearance_audit_v1'
    signature = {
        'manifest_sha256': file_hash(manifest_path),
        'clip': row,
        'raster_sha256': file_hash(raster_path),
        'topology_sha256': file_hash(baseline / 'topology.npz'),
        'appearance': config['appearance'],
        'checkpoints': {name: None if path is None else {
            'path': str(path), 'sha256': file_hash(path)} for name, path in paths.items()},
        'source_sha256': code_provenance()['source_sha256'],
        'vlm_loaded': False,
        'official_test_used': False,
    }
    immutable_json(output / 'contract.json', {
        'signature': signature,
        'command': shlex.join([sys.executable, *sys.argv]),
    })

    colors = {name: load_colors(path, vertices, faces, config['appearance'])
              for name, path in paths.items()}
    gray = colors['gray']
    with torch.no_grad():
        images = {name: render_colors(value, cache) for name, value in colors.items()}
    results = {}
    for name in paths:
        pixel_residual = images[name].float() - images['gray'].float()
        stats = color_statistics(colors[name], gray)
        stats.update({
            'rendered_pixel_residual_rms': float(pixel_residual.square().mean().sqrt()),
            'rendered_pixel_residual_max_abs': float(pixel_residual.abs().max()),
            'changed_output_values': int((pixel_residual.abs() > 1e-7).sum()),
            'contact_sheet': f'previews/{name}.png',
        })
        contact_sheet(images[name], f'{name} | {row["id"]} | {row["action"]}',
                      output / stats['contact_sheet'])
        results[name] = stats
    summary = {
        'complete': True,
        'clip': row,
        'conditions': results,
        'vlm_loaded': False,
        'official_test_used': False,
        'contract': signature,
    }
    atomic_json(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    audit(args.root.resolve())


if __name__ == '__main__':
    main()
