"""CPU-only audit of appearance checkpoints, renderer changes, and color capacity."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, load_config

ROOT = Path(__file__).resolve().parents[1]


def color_stats(colors, gray):
    difference = (colors - gray).abs()
    return {'rgb_mean': colors.mean(0).tolist(), 'rgb_min': colors.min(0).values.tolist(),
            'rgb_max': colors.max(0).values.tolist(), 'spatial_rgb_std': colors.std(0).tolist(),
            'mean_absolute_change_255': float(difference.mean() * 255),
            'max_absolute_change_255': float(difference.max() * 255)}


def capacity_probe(coordinates, model):
    # A separate synthetic target tests parameterization capacity, not HAR accuracy.
    indices = torch.linspace(0, len(coordinates) - 1, 512).long()
    points = coordinates[indices]
    target = torch.sigmoid(10 * points)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    initial = float((model.network(points).sigmoid() - target).square().mean().detach())
    for _ in range(300):
        optimizer.zero_grad()
        loss = (model.network(points).sigmoid() - target).square().mean()
        loss.backward()
        optimizer.step()
    colors = model.network(points).sigmoid().detach()
    return {'synthetic_only': True, 'steps': 300, 'initial_mse': initial,
            'final_mse': float((colors - target).square().mean()),
            'rgb_min': colors.min(0).values.tolist(), 'rgb_max': colors.max(0).values.tolist(),
            'mean_absolute_change_255': float((colors - model.gray).abs().mean() * 255)}


def diagnose(config):
    torch.set_num_threads(2)
    root = Path(config['output_root'])
    with np.load(root / 'topology.npz') as top:
        vertices, faces = top['vertices'].copy(), top['faces'].copy()
    initial = StaticMeshAppearance(vertices, faces, **config['appearance'])
    gray = initial.gray.expand(len(vertices), 3)
    best = list((root / 'runs/pilot/best').glob('*.ckpt'))
    if len(best) != 1:
        raise ValueError('Expected one selected checkpoint')
    colors = {'gray': gray}
    result = {'selected': {}, 'final': {}}
    for name, path in [('selected', best[0]), ('final', root / 'runs/pilot/final.ckpt')]:
        payload = torch.load(path, map_location='cpu', weights_only=True)
        model = StaticMeshAppearance(vertices, faces, **config['appearance'])
        model.load_state_dict({k.removeprefix('appearance.'): v for k, v in payload['state_dict'].items()}, strict=True)
        colors[name] = model().detach()
        smooth, neutral = model.regularization(colors[name])
        optimizer = payload['optimizer_states'][0]['state']
        result[name] = {'step': payload['global_step'], 'checkpoint': str(path), 'checkpoint_sha256': file_hash(path),
                        **color_stats(colors[name], model.gray),
                        'weighted_gray_loss': float(neutral * config['training']['gray_weight']),
                        'weighted_smoothness_loss': float(smooth * config['training']['smoothness_weight']),
                        'optimizer_steps': [float(state['step']) for state in optimizer.values()],
                        'optimizer_momentum_norms': [float(state['exp_avg'].norm()) for state in optimizer.values()]}
    csv_rows = list(csv.DictReader((root / 'runs/pilot/metrics/version_0/metrics.csv').open()))
    result['validation'] = [{'step': int(row['step']) + 1, 'accuracy': float(row['val/accuracy']), 'nll': float(row['val/nll'])}
                            for row in csv_rows if row['val/accuracy']]
    rows = json.loads((root / 'manifests/demo60.json').read_text())['clips']
    name = rows[0]['sequence_id']
    with np.load(root / 'raster' / f'{name}.npz') as cache:
        arrays = {key: torch.from_numpy(cache[key].copy()) for key in cache.files}
    with torch.no_grad():
        images = {key: render_colors(value, arrays) for key, value in colors.items()}
    mask = images['gray'].sum(1) > 0
    result['rendered_clip'] = {'sequence_id': name, 'foreground_pixels': int(mask.sum())}
    for key in ('selected', 'final'):
        difference = (images[key] - images['gray']).abs().permute(0, 2, 3, 1)[mask]
        result[key]['foreground_pixel_mae_255'] = float(difference.mean() * 255)
        result[key]['foreground_pixel_max_255'] = float(difference.max() * 255)
    media = root / 'preview' / result['selected']['checkpoint_sha256'][:12]
    saved_gray = np.stack([np.asarray(Image.open(media / 'gray' / name / f'{i:02d}.png')).astype(np.int16) for i in range(12)])
    saved_learned = np.stack([np.asarray(Image.open(media / 'learned' / name / f'{i:02d}.png')).astype(np.int16) for i in range(12)])
    exported_delta = np.abs(saved_gray - saved_learned)[mask.numpy()]
    result['rendered_clip'].update(exported_foreground_mae_255=float(exported_delta.mean()),
        exported_foreground_max_255=int(exported_delta.max()),
        gray_video_sha256=file_hash(media / 'gray' / name / 'video.webm'),
        learned_video_sha256=file_hash(media / 'learned' / name / 'video.webm'))
    for key, exported in [('gray', saved_gray), ('selected', saved_learned)]:
        expected = images[key].permute(0, 2, 3, 1).mul(255).round().byte().numpy().astype(np.int16)
        if np.abs(expected - exported).max() > 1:
            raise ValueError(f'Saved {key} pixels do not match the checkpoint renderer')
    result['rendered_clip']['export_matches_renderer_within_one_level'] = True

    frame = 0
    yy, xx = np.where(mask[frame].numpy())
    crop = (max(0, int(xx.min()) - 10), max(0, int(yy.min()) - 10),
            min(images['gray'].shape[-1], int(xx.max()) + 11), min(images['gray'].shape[-2], int(yy.max()) + 11))
    titles = ['Gray baseline', f'Learned step {result["selected"]["step"]} (selected)',
              f'Learned step {result["final"]["step"]} (diagnostic only)', 'Selected difference x20']
    panels = [images['gray'][frame], images['selected'][frame], images['final'][frame],
              (images['selected'][frame] - images['gray'][frame]).abs().mul(20).clamp(0, 1)]
    sheet = Image.new('RGB', (320 * 4, 460), 'white')
    draw = ImageDraw.Draw(sheet)
    folder = root / 'inspection'
    folder.mkdir(exist_ok=True)
    result['panels'] = []
    keys = ('gray', 'selected', 'final', 'difference')
    for index, (title, panel) in enumerate(zip(titles, panels)):
        image = Image.fromarray(panel.permute(1, 2, 0).mul(255).round().byte().numpy()).crop(crop)
        factor = min(300 / image.width, 390 / image.height)
        image = image.resize((round(image.width * factor), round(image.height * factor)), Image.Resampling.NEAREST)
        single = Image.new('RGB', (300, 390), 'black')
        single.paste(image, ((300 - image.width) // 2, (390 - image.height) // 2))
        relative = f'inspection/appearance_{keys[index]}.png'
        single.save(root / relative)
        result['panels'].append({'title': title, 'image': relative})
        sheet.paste(image, (index * 320 + (320 - image.width) // 2, 40 + (390 - image.height) // 2))
        draw.text((index * 320 + 10, 12), title, fill='black')
    draw.text((10, 435), f'{name}, frame 1; identical geometry/camera/shading. Last column is amplified, not actual color.', fill='black')
    folder = root / 'inspection'
    folder.mkdir(exist_ok=True)
    sheet.save(folder / 'appearance_comparison.png')
    torch.manual_seed(0)
    probe = StaticMeshAppearance(vertices, faces, **config['appearance'])
    result['capacity_probe'] = capacity_probe(probe.coordinates, probe)
    result['comparison_image'] = 'inspection/appearance_comparison.png'
    atomic_json(root / 'appearance_diagnostics.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    args = parser.parse_args()
    diagnose(load_config(args.config))
