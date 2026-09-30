"""CPU-only HTML report for matched-prompt, extended Phase 1 experiments."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import torch

from motion_understanding.models.diagnostic_mesh_colors import PerClipSurfaceColors, PerClipVertexColors
from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint

ROOT = Path(__file__).resolve().parents[1]
MILESTONES = (200, 500, 1000, 1500, 2000)


def read_predictions(path, clips):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    lookup = {row['sequence_id']: row for row in rows}
    if len(lookup) != len(rows) or set(lookup) != {row['id'] for row in clips}:
        raise ValueError(f'Incomplete or duplicate predictions: {path}')
    if any(row.get('prompt_mode') != 'training' for row in rows):
        raise ValueError('Report only accepts predictions using the training prompt')
    return lookup


def read_point(directory, condition, step, clips, prompt):
    summary = json.loads((directory / 'summary.json').read_text())
    if not summary.get('complete') or summary.get('evaluation_prompt') != prompt:
        raise ValueError(f'Evaluation prompt mismatch or incomplete summary: {directory}')
    if not summary.get('prompt_matches_training') or summary['training_prompt'] != prompt:
        raise ValueError('Training and evaluation prompts differ')
    rows = read_predictions(directory / condition / 'predictions.jsonl', clips)
    measurements = summary['conditions'][condition]
    correct = sum(row['correct'] for row in rows.values())
    if correct != measurements['free_generation']['correct']:
        raise ValueError('Summary accuracy disagrees with predictions')
    return {'step': step, 'correct': correct, 'total': len(rows), 'accuracy': correct / len(rows),
            'nll': measurements['matched_mean_target_nll'], 'predictions': rows,
            'vertex_delta_rms': float(np.mean([r['color']['gray_residual_rms'] for r in rows.values()])),
            'foreground_pixel_delta_rms': float(np.mean([r['foreground_pixel_delta_rms'] for r in rows.values()]))}


def load_runs(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('official_test_used') is not False or manifest['split'] != 'train':
        raise ValueError('Report requires the training-only manifest')
    runs = []
    for folder in sorted((root / 'runs').iterdir()):
        contract_path = folder / 'contract.json'
        if not contract_path.is_file():
            continue
        contract = json.loads(contract_path.read_text())
        if file_hash(Path(contract['manifest'])) != contract['manifest_sha256']:
            raise ValueError('Training manifest changed')
        original = json.loads(Path(contract['manifest']).read_text())
        if original != manifest:
            raise ValueError('Report manifest differs from the experiment')
        prompt = contract['training_prompt']
        if prompt != contract['evaluation_prompt'] or not contract['training_only']:
            raise ValueError('Not a matched-prompt training diagnostic')
        if not (folder / 'baseline/summary.json').is_file():
            continue
        baseline = read_point(folder / 'baseline', 'gray', 0, manifest['clips'], prompt)
        points = [read_point(path.parent, 'learned', int(path.parent.name[4:]), manifest['clips'], prompt)
                  for path in sorted((folder / 'curves').glob('step*/summary.json'))]
        completed = folder / 'COMPLETED.json'
        if completed.exists():
            completion = json.loads(completed.read_text())
            if completion['contract_id'] != fingerprint(contract) or not points or points[-1]['step'] != contract['steps']:
                raise ValueError('Completion metadata does not match the final evaluated checkpoint')
        representation = {'per_clip': 'Grid cells', 'per_vertex': 'Per vertex', 'shared': 'Shared MLP'}[contract['kind']]
        runs.append({'id': folder.name, 'kind': contract['kind'], 'representation': representation,
                     'learning_rate': contract['learning_rate'],
                     'seed': contract['seed'], 'gpu': contract['config']['physical_gpu'],
                     'target_steps': contract['steps'], 'complete': completed.is_file(),
                     'prompt': prompt, 'config': contract['config'], 'contract_id': fingerprint(contract),
                     'baseline': baseline, 'points': points, 'media_steps': [],
                     'checkpoints': {}, 'folder': str(folder)})
    runs.sort(key=lambda run: (run['kind'], run['learning_rate'], run['seed']))
    if not runs:
        raise ValueError('No complete matched gray baseline is available yet')
    if len({run['prompt'] for run in runs}) != 1:
        raise ValueError('Trials used different prompts')
    return manifest, runs


def export_video(images, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = images.detach().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).contiguous().numpy()
    height, width = frames.shape[1:3]
    temporary = path.with_suffix('.part.webm')
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
                    '-video_size', f'{width}x{height}', '-framerate', '3', '-i', 'pipe:0', '-an',
                    '-c:v', 'libvpx-vp9', '-lossless', '1', '-pix_fmt', 'gbrp', '-threads', '2',
                    '-y', str(temporary)], input=frames.tobytes(), check=True)
    temporary.replace(path)
    Image.fromarray(frames[len(frames) // 2]).save(path.with_suffix('.png'))


def export_media(root, output, manifest, runs):
    config = runs[0]['config']
    baseline_root = Path(config['baseline_root'])
    with np.load(baseline_root / 'topology.npz', allow_pickle=False) as data:
        vertices, faces = data['vertices'].copy(), data['faces'].copy()
    gray = torch.tensor(config['appearance']['gray']).expand(len(vertices), 3)
    clips = manifest['clips']
    models = []
    for run in runs:
        if run['config']['appearance'] != config['appearance'] or run['config']['baseline_root'] != config['baseline_root']:
            raise ValueError('Report trials do not share the same renderer and neutral appearance')
        for point in run['points']:
            step = point['step']
            if step not in MILESTONES:
                continue
            checkpoint = Path(run['folder']) / f'curves/step{step:04d}/appearance.ckpt'
            payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if payload['global_step'] != step or payload['hyper_parameters']['contract_id'] != run['contract_id']:
                raise ValueError('Display checkpoint does not match the evaluated step')
            if run['kind'] == 'per_clip':
                model = PerClipSurfaceColors(vertices, len(clips), config['appearance']['gray'],
                                             config['training']['grid_bins'])
            elif run['kind'] == 'per_vertex':
                model = PerClipVertexColors(vertices, len(clips), config['appearance']['gray'])
            else:
                model = StaticMeshAppearance(vertices, faces, **config['appearance'])
            model.load_state_dict({k.removeprefix('appearance.'): v for k, v in payload['state_dict'].items()}, strict=True)
            model.eval()
            run['media_steps'].append(step)
            run['checkpoints'][str(step)] = {'sha256': file_hash(checkpoint), 'global_step': step}
            models.append((run, step, model))
    with torch.inference_mode():
        for index, clip in enumerate(clips):
            raster = baseline_root / 'raster' / f'{clip["id"]}.npz'
            marker = json.loads(raster.with_suffix('.json').read_text())
            if file_hash(raster) != marker['sha256']:
                raise ValueError(f'Raster changed: {clip["id"]}')
            with np.load(raster, allow_pickle=False) as data:
                cache = {key: torch.from_numpy(data[key].copy()) for key in data.files}
            variations = [('gray', gray, {'gray': config['appearance']['gray']})]
            for run, step, model in models:
                colors = model(index) if run['kind'] in ('per_clip', 'per_vertex') else model()
                variations.append((f'{run["id"]}/step{step:04d}', colors, run['checkpoints'][str(step)]))
            for name, colors, identity in variations:
                path = output / 'media' / name / f'{clip["id"]}.webm'
                metadata = path.with_suffix('.json')
                contract = {'raster_sha256': marker['sha256'], 'appearance': identity,
                            'fps': 3, 'frames': int(cache['shape'][0]), 'encoding': 'lossless_vp9_gbrp_8bit',
                            'colors_sha256': fingerprint(colors.tolist())}
                if metadata.exists():
                    prior = json.loads(metadata.read_text())
                    if prior['contract'] != contract or file_hash(path) != prior['video_sha256']:
                        raise ValueError(f'Display media identity mismatch: {path}')
                else:
                    export_video(render_colors(colors, cache), path)
                    atomic_json(metadata, {'contract': contract, 'video_sha256': file_hash(path)})
            print(f'Report videos {index + 1}/{len(clips)}', flush=True)


def plots(output, runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    palette = ['#007f73', '#c04f73', '#795b1d', '#366bc1']
    for key, title, ylabel, scale in [('accuracy', 'Training-set accuracy', 'Correct clips (%)', 100),
                                     ('nll', 'Fixed-set target loss', 'Mean target NLL', 1),
                                     ('foreground_pixel_delta_rms', 'Foreground color change', 'RGB RMS (0-255)', 255)]:
        fig, ax = plt.subplots(figsize=(5.2, 3.3), layout='constrained')
        for index, run in enumerate(runs):
            points = [run['baseline'], *run['points']]
            label = f'{run["representation"]} / LR {run["learning_rate"]:g}'
            ax.plot([p['step'] for p in points], [p[key] * scale for p in points],
                    color=palette[index % len(palette)], marker='o', markersize=3, label=label)
        ax.set(title=title, xlabel='Optimizer step', ylabel=ylabel, xlim=(0, max(r['target_steps'] for r in runs)))
        if key == 'accuracy':
            ax.set_ylim(0, 103)
        else:
            ax.set_ylim(bottom=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e5e7e9', linewidth=.7)
        ax.legend(frameon=False, loc='best')
        fig.savefig(output / f'{key}.png', dpi=150, facecolor='white')
        plt.close(fig)


def render(root):
    torch.set_num_threads(2)
    manifest, runs = load_runs(root)
    output = root / 'report'
    output.mkdir(parents=True, exist_ok=True)
    export_media(root, output, manifest, runs)
    plots(output, runs)
    payload = {'generated_utc': datetime.now(timezone.utc).isoformat(), 'training_only': True,
               'clips': manifest['clips'], 'labels': manifest['action_labels'], 'runs': runs,
               'milestones': list(MILESTONES), 'complete': len(runs) >= 2 and all(run['complete'] for run in runs)}
    atomic_json(output / 'data.json', payload)
    encoded = json.dumps(payload).replace('<', '\\u003c').replace('&', '\\u0026')
    template = (ROOT / 'data_preprocessing/templates/mesh_phase1_extended.html').read_text()
    html = template.replace('__REPORT_DATA__', encoded)
    temporary = output / 'index.part.html'
    temporary.write_text(html)
    temporary.replace(output / 'index.html')
    print(output / 'index.html', flush=True)
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    render(parser.parse_args().root)
