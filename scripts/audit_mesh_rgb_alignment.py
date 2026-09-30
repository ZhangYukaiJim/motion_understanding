"""CPU-only preview and alignment audit of training RGB/mesh supervision."""
import argparse
import json
from pathlib import Path
import shlex
import sys
import time

import torch

from mesh_phase1_measurements import contact_sheet
from motion_understanding.data.mesh_rgb_teacher import raster_foreground, read_aligned_rgb
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json
from prepare_mesh_accuracy import code_provenance
from run_mesh_accuracy import ReadOnlyRasters, load_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = json.loads((args.root/'config.json').read_text())
    path, manifest = load_manifest(args.root, 'tiny')
    baseline = Path(config['baseline_root'])
    output = args.root/'audits/rgb_alignment_v1'
    if output.exists():
        raise ValueError('Preserve existing RGB alignment audit')
    immutable_json(output/'contract.json', {'manifest_sha256': file_hash(path),
        'config': config, 'provenance': code_provenance(), 'command': shlex.join([sys.executable, *sys.argv]),
        'training_only': True, 'teacher_roi': 'Exact cached MHR silhouette, fractional supersample coverage',
        'mesh_input_change': False, 'crop': False,
        'rgb_resize': 'Bicubic antialiased to native mesh render H/W; then multiply coverage',
        'timestamps': 'Sequential RGB decode at original zero-based source frame indices',
        'limitations': 'Projected mesh is not ground-truth person segmentation; no recovery of hidden objects.'})
    dataset = ReadOnlyRasters(baseline, manifest)
    started, rows = time.monotonic(), []
    for batch in dataset:
        row, cache = batch['record'], batch['cache']
        clip_path = baseline/'poses'/row['id']/'clip.json'
        clip = json.loads(clip_path.read_text())
        if clip['id'] != row['id'] or clip['rgb_path'] != row['rgb_path']:
            raise ValueError('Mesh fit and training manifest disagree on RGB identity')
        mask = raster_foreground(cache)
        rgb = read_aligned_rgb(clip, tuple(mask.shape[-2:]))
        if len(rgb) != len(mask):
            raise ValueError('RGB/mesh sampled frame count mismatch')
        foreground = rgb*mask
        gray = torch.tensor(config['appearance']['gray']).expand(int(cache['vertex_ids'].max())+1, 3)
        mesh = render_colors(gray, cache)
        for name, images in [('rgb', rgb), ('masked_rgb', foreground), ('mesh', mesh),
                             ('overlay', rgb*.5+mesh*.5)]:
            contact_sheet(images, output/'previews'/row['id']/f'{name}.png')
        rows.append({'id': row['id'], 'clip_sha256': file_hash(clip_path),
                     'rgb_sha256': file_hash(clip['rgb_path']), 'frames': len(rgb),
                     'source_indices': clip['frame_indices'], 'timestamps': [x['timestamp'] for x in clip['frames']],
                     'frame_coverage': mask.mean((1, 2, 3)).tolist(),
                     'visible_frames': int((mask.sum((1, 2, 3)) > 0).sum()),
                     'maximum_people': max(x['person_count'] for x in clip['frames'])})
    result = {'complete': True, 'training_only': True, 'test_evaluation': False,
              'clips': len(rows), 'rows': rows, 'wall_seconds_cpu': time.monotonic()-started,
              'visual_inspection_pending': True}
    atomic_json(output/'result.json', result)
    print(json.dumps({'clips': len(rows), 'seconds': result['wall_seconds_cpu'], 'output': str(output)}))


if __name__ == '__main__':
    main()
