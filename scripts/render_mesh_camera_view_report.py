"""Build the camera-orbit report without loading a VLM or altering cached views."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint
from render_mesh_phase1_extended_report import export_video
from run_mesh_camera_view_sweep import ANGLES, OUTPUT, angle_name, summarize, validate_raster

ROOT = Path(__file__).resolve().parents[1]


def load_evidence(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    contract = json.loads((root / 'contract.json').read_text())
    summary = json.loads((root / 'summary.json').read_text())
    if not summary['complete'] or not summary['training_only'] or tuple(contract['angles_degrees']) != ANGLES:
        raise ValueError('Camera sweep is not complete or has a different angle contract')
    if file_hash(contract['manifest']) != contract['manifest_sha256'] or manifest != json.loads(Path(contract['manifest']).read_text()):
        raise ValueError('Manifest has changed')
    if file_hash(Path(contract['baseline_root']) / 'topology.npz') != contract['topology_sha256']:
        raise ValueError('Topology has changed')
    ids = [row['id'] for row in manifest['clips']]
    records = []
    for angle in ANGLES:
        for name in ids:
            path = root / 'predictions' / angle_name(angle) / f'{name}.json'
            cache = root / 'rasters' / angle_name(angle) / f'{name}.npz'
            marker = validate_raster(cache, cache.with_suffix('.json'), fingerprint(contract),
                Path(contract['baseline_root']) / 'poses' / name / 'clip.json')
            row = json.loads(path.read_text())
            if row['contract_id'] != fingerprint(contract) or row['raster_sha256'] != marker['sha256']:
                raise ValueError(f'Prediction does not match raster: {path}')
            if row['prompt'] != contract['prompt'] or row['yaw_degrees'] != angle or row['sequence_id'] != name:
                raise ValueError(f'Prediction identity changed: {path}')
            records.append(row)
    if summarize(records, manifest) != summary:
        raise ValueError('Completed sweep summary does not agree with individual predictions')
    return manifest, contract, summary, records


def export_media(root, output, contract, manifest):
    torch.set_num_threads(2)
    with np.load(Path(contract['baseline_root']) / 'topology.npz', allow_pickle=False) as topology:
        count = len(topology['vertices'])
    gray = torch.tensor(contract['gray'], dtype=torch.float32).expand(count, 3)
    with torch.inference_mode():
        for idx, clip in enumerate(manifest['clips'], 1):
            for angle in ANGLES:
                name = clip['id']
                source = root / 'rasters' / angle_name(angle) / f'{name}.npz'
                target = output / 'media' / angle_name(angle) / f'{name}.webm'
                marker = validate_raster(source, source.with_suffix('.json'), fingerprint(contract),
                    Path(contract['baseline_root']) / 'poses' / name / 'clip.json')
                stamp = target.with_suffix('.json')
                expected = {'source_raster_sha256': marker['sha256'], 'gray': contract['gray'],
                            'frames': len(contract['frames'][idx - 1]), 'fps': 3,
                            'codec': 'lossless_vp9_gbrp_8bit'}
                if stamp.exists():
                    old = json.loads(stamp.read_text())
                    if old['contract'] != expected or file_hash(target) != old['video_sha256']:
                        raise ValueError(f'Camera preview altered: {target}')
                    continue
                with np.load(source, allow_pickle=False) as data:
                    cache = {key: torch.from_numpy(data[key].copy()) for key in data.files}
                export_video(render_colors(gray, cache), target)
                atomic_json(stamp, {'contract': expected, 'video_sha256': file_hash(target)})
            print(f'PREVIEW {idx}/{len(manifest["clips"])} {clip["id"]}', flush=True)


def plot_charts(output, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    angles = summary['angles_degrees']
    correct = [summary['per_view'][str(a)]['correct'] for a in angles]
    flips = [summary['per_view'][str(a)]['changed_predictions_vs_original'] for a in angles]
    labels = [f'{a:+d}°' if a else '0°' for a in angles]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
    for ax, values, label, maximum, color in [
        (axes[0], correct, 'Correct / 16', 16, '#008677'),
        (axes[1], flips, 'Changed predictions / 16', 16, '#b34e6a')]:
        bars = ax.bar(range(len(angles)), values, color=[color if a else '#535b67' for a in angles], width=.66)
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.set_xticks(range(len(angles)), labels)
        ax.set_ylim(0, maximum + 2)
        ax.set_ylabel(label)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
    fig.savefig(output / 'view_comparison.png', dpi=150, facecolor='white')
    plt.close(fig)


def render(root=OUTPUT):
    manifest, contract, summary, records = load_evidence(root)
    output = root / 'report'
    output.mkdir(parents=True, exist_ok=True)
    export_media(root, output, contract, manifest)
    plot_charts(output, summary)
    payload = {'generated_utc': datetime.now(timezone.utc).isoformat(), 'contract': contract,
               'summary': summary, 'clips': manifest['clips'], 'records': records}
    atomic_json(output / 'data.json', payload)
    template = (ROOT / 'data_preprocessing/templates/mesh_camera_view_report.html').read_text()
    escaped = json.dumps(payload).replace('<', '\\u003c').replace('&', '\\u0026')
    temporary = output / 'index.part.html'
    temporary.write_text(template.replace('__REPORT_DATA__', escaped))
    temporary.replace(output / 'index.html')
    print(output / 'index.html', flush=True)


if __name__ == '__main__':
    render()
