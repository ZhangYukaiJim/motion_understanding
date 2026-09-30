"""Matched 48-way evaluation of static and track-aware handcrafted appearances."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from evaluate_mesh_appearance import strict_label
from mesh_phase1_measurements import contact_sheet
from motion_understanding.data.mesh_motion import speed_rgb
from motion_understanding.models.qwen_candidate_action import QwenCandidateAction
from motion_understanding.rendering.dynamic_mesh import render_instance_colors
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from run_mesh_accuracy import append, controls, load_manifest, paired_changes, summarize
from run_mesh_appearance_demo import demo_gpu_lease
from run_mesh_phase2_handcrafted import palettes


CONDITIONS = ('gray', 'static100', 'static1000', 'anatomical_bands', 'left_right', 'speed', 'temporal_hue')
CRITICAL_SOURCES = (
    'scripts/run_mesh_phase2_instances.py', 'scripts/run_mesh_phase2_handcrafted.py',
    'scripts/prepare_mesh_accuracy.py', 'scripts/evaluate_mesh_appearance.py',
    'scripts/run_mesh_accuracy.py', 'scripts/mesh_phase1_measurements.py',
    'scripts/run_mesh_appearance_demo.py',
    'src/motion_understanding/data/mesh_motion.py',
    'src/motion_understanding/rendering/dynamic_mesh.py',
    'src/motion_understanding/rendering/fixed_mesh.py',
    'src/motion_understanding/models/mesh_appearance.py',
    'src/motion_understanding/models/frozen_qwen_action.py',
    'src/motion_understanding/models/qwen_candidate_action.py',
    'src/motion_understanding/utils/mesh_experiment.py',
)
ENCODING_NOTE = (
    '\nRendering note: These meshes may use synthetic color encodings, not clothing or objects. '
    'Stable spatial colors distinguish body regions or opposite body sides. '
    'In speed-colored meshes, blue indicates lower vertex speed and orange higher speed; '
    'neutral gray indicates unavailable motion information. '
    'A whole-body blue-to-orange progression can instead indicate elapsed video time. '
    'Uniform or nearly gray meshes have no explicit motion color encoding. '
    'Use geometry, motion, interactions and these cues when present; do not infer visible objects from color.'
)


def prompt_for(labels, profile):
    if profile not in ('direct', 'encoding'):
        raise ValueError('Unknown prompt profile')
    return direct_prompt(labels) + (ENCODING_NOTE if profile == 'encoding' else '')


class InstanceInputs:
    def __init__(self, root, manifest):
        root = Path(root)
        self.features = root / 'motion_features_v1'
        self.rasters = root / 'motion_rasters_v2'
        self.feature_id = fingerprint(json.loads((self.features / 'contract.json').read_text()))
        raster_contract = json.loads((self.rasters / 'contract.json').read_text())
        if raster_contract['parent_feature_contract_sha256'] != file_hash(self.features / 'contract.json'):
            raise ValueError('Instance rasters must reference the current motion feature contract')
        self.raster_id = fingerprint(raster_contract)
        self.hashes = {}
        for row in manifest['clips']:
            if row['id'] in self.hashes:
                raise ValueError('Duplicate input clip ID')
            sources = {}
            for name, folder, expected in [('features', self.features/'features', self.feature_id),
                                            ('rasters', self.rasters/'rasters', self.raster_id)]:
                path = folder / f'{row["id"]}.npz'
                marker = json.loads(path.with_suffix('.json').read_text())
                if marker['contract_id'] != expected or marker['sha256'] != file_hash(path):
                    raise ValueError(f'Invalid {name} cache for {row["id"]}')
                if name == 'rasters' and not marker['exact_gray_parity']:
                    raise ValueError('Gray parity is required for every clip')
                if name == 'rasters' and marker['features_sha256'] != sources['features']:
                    raise ValueError('Instance raster and motion features must come from the same fit')
                sources[name] = marker['sha256']
            self.hashes[row['id']] = sources

    def load(self, name, device):
        if name not in self.hashes:
            raise ValueError('Clip is outside the frozen input manifest')
        with np.load(self.features / 'features' / f'{name}.npz', allow_pickle=False) as arrays:
            features = {key: arrays[key].copy() for key in ('speed', 'speed_valid', 'timestamps', 'person_counts')}
        with np.load(self.rasters / 'rasters' / f'{name}.npz', allow_pickle=False) as arrays:
            cache = {key: arrays[key].copy() for key in arrays.files}
        validate_inputs(features, cache)
        cache = {key: torch.from_numpy(value).to(device) for key, value in cache.items()}
        return features, cache


def validate_inputs(features, cache):
    speed, valid = features['speed'], features['speed_valid']
    times, counts = features['timestamps'], features['person_counts']
    if speed.ndim != 3 or min(speed.shape) < 1 or not np.isfinite(speed).all() or (speed < 0).any():
        raise ValueError('Expected finite nonnegative speeds [T,M,V]')
    frames, people, vertices = speed.shape
    if valid.shape != (frames, people) or valid.dtype != np.bool_:
        raise ValueError('Expected boolean speed validity [T,M]')
    if counts.shape != (frames,) or counts.dtype.kind not in 'iu' or (counts < 0).any() or (counts > people).any():
        raise ValueError('Invalid per-frame person counts')
    if times.shape != (frames,) or not np.isfinite(times).all() or (np.diff(times) < 0).any():
        raise ValueError('Expected finite nondecreasing frame timestamps')
    present = np.arange(people)[None] < counts[:, None]
    if (valid & ~present).any() or valid[0].any() or valid[1:][np.diff(times) == 0].any():
        raise ValueError('Motion validity includes missing people or invalid time differences')
    shape = cache['shape']
    if int(cache['version']) != 2 or shape.shape != (3,) or shape[0] != frames or (shape <= 0).any():
        raise ValueError('Instance raster shape/version disagrees with motion features')
    pixels, instances, ids = cache['pixel_indices'], cache['instance_ids'], cache['vertex_ids']
    if pixels.ndim != 1 or instances.shape != pixels.shape or ids.shape != (len(pixels), 3):
        raise ValueError('Instance raster arrays disagree')
    if any(values.dtype.kind not in 'iu' for values in (pixels, instances, ids)):
        raise ValueError('Instance raster indices must be integers')
    if len(pixels) and ((pixels < 0).any() or (pixels >= np.prod(shape)).any() or (np.diff(pixels.astype(np.int64)) <= 0).any()):
        raise ValueError('Instance raster pixels must be unique, ordered and within bounds')
    frame_ids = pixels // (int(shape[1]) * int(shape[2]))
    if ((instances < 0).any() or (instances >= counts[frame_ids]).any()
            or (ids < 0).any() or (ids >= vertices).any()):
        raise ValueError('Instance raster refers to an absent person or vertex')
    if (cache['weights'].shape != ids.shape or cache['shade'].shape != pixels.shape
            or not np.isfinite(cache['weights']).all() or not np.isfinite(cache['shade']).all()
            or int(cache['supersample']) < 1):
        raise ValueError('Invalid raster weights, shading or supersample factor')


def appearance(condition, tables, vertices, features, scale):
    if condition not in CONDITIONS:
        raise ValueError('Unknown appearance condition')
    frames, people, v = features['speed'].shape
    if tables['gray'].shape != (v, 3) or len(vertices) != v:
        raise ValueError('Color topology disagrees with motion features')
    if condition in tables:
        return tables[condition].expand(frames, people, v, 3)
    if condition == 'speed':
        return speed_rgb(features['speed'], features['speed_valid'], tables['gray'], scale)
    # Match the original handcrafted pilot's float32 timestamp color contract.
    colors = palettes(vertices, features['timestamps'].astype(np.float32), tables['gray'])[condition]
    return colors[:, None].expand(frames, people, v, 3)


def load_predictions(path, manifest, condition, profile, candidates=False):
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    if lines and not lines[-1].endswith('\n'):
        raise ValueError('Incomplete prediction tail; inspect before resuming')
    rows = list(map(json.loads, lines))
    by_id = {row['id']: row for row in manifest['clips']}
    seen = set()
    for row in rows:
        name = row['sequence_id']
        if name in seen or name not in by_id:
            raise ValueError('Resumed predictions do not match frozen manifest')
        expected = by_id[name]
        if (row['condition'] != condition or row['profile'] != profile
                or row['action'] != expected['action'] or row['subject'] != expected['subject']):
            raise ValueError('Resumed prediction metadata disagrees with evaluation contract')
        parsed = strict_label(row['response'], manifest['action_labels'])
        if row['parsed_label'] != parsed or row['correct'] != (parsed == expected['action']):
            raise ValueError('Resumed prediction disagrees with the frozen parser')
        if candidates and ('candidate' not in row or row.get('candidate_prediction') != row['candidate']['prediction']):
            raise ValueError('Resumed prediction is missing candidate scores')
        seen.add(name)
    return rows


def save_contract(path, signature, metadata):
    if path.exists():
        if json.loads(path.read_text())['signature'] != signature:
            raise ValueError('Changed evaluation contract; use a new version, never mix predictions')
    else:
        immutable_json(path, {'signature': signature, **metadata})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--split', choices=['pilot20', 'train_probe', 'val'], default='val')
    parser.add_argument('--profile', choices=['direct', 'encoding'], default='direct')
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    parser.add_argument('--wall-minutes', type=float, default=90)
    parser.add_argument('--candidates', action='store_true')
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=list(CONDITIONS))
    args = parser.parse_args()
    if 'gray' not in args.conditions or len(set(args.conditions)) != len(args.conditions):
        parser.error('Every comparison requires exactly one Gray control')
    if not 0 < args.wall_minutes <= 120:
        parser.error('A single validation batch is capped at two hours')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.set_num_threads(4)
    config = json.loads((args.root / 'config.json').read_text())
    manifest_path, manifest = load_manifest(args.root, args.split)
    source = InstanceInputs(args.root, manifest)
    norm_path = args.root / 'motion_features_v1/speed_normalization.json'
    normalization = json.loads(norm_path.read_text())
    if not normalization['training_only'] or normalization['source_manifest_sha256'] != file_hash(args.root/'manifests/train_probe.json'):
        raise ValueError('Speed scale must be fitted on the frozen training probe')
    folder = args.root / 'phase2' / f'instances_{args.split}_{args.profile}_v1'
    prompt = prompt_for(manifest['action_labels'], args.profile)
    signature = {'config': config, 'manifest_sha256': file_hash(manifest_path), 'input_hashes': source.hashes,
        'feature_contract_id': source.feature_id, 'raster_contract_id': source.raster_id,
        'topology_sha256': file_hash(Path(config['baseline_root'])/'topology.npz'),
        'normalization_sha256': file_hash(norm_path), 'conditions': args.conditions, 'prompt': prompt,
        'candidate_scores': args.candidates, 'profile': args.profile, 'seed': config['seed'],
        'controls': {key: file_hash(config[key]) for key in ('selected_checkpoint', 'final_checkpoint')}}
    provenance = code_provenance()
    signature['source_sha256'] = {p: provenance['source_sha256'][p] for p in CRITICAL_SOURCES}
    contract_path = folder / 'contract.json'
    save_contract(contract_path, signature, {'provenance': provenance,
        'command': shlex.join([sys.executable, *sys.argv]), 'gpu': args.gpu,
        'automatic_skeletonllm_resume': False, 'test_evaluation': False})
    output = {condition: load_predictions(folder/condition/'predictions.jsonl', manifest, condition,
                                          args.profile, args.candidates) for condition in args.conditions}
    if (folder/'summary.json').exists():
        if any(len(rows) != len(manifest['clips']) for rows in output.values()):
            raise ValueError('Complete summary has incomplete underlying predictions')
        print('Already complete:', folder)
        return
    with demo_gpu_lease({**config, 'physical_gpu': args.gpu}, args.allow_gpu_pid):
        tables, _, vertices, _ = controls(config)
        host = QwenCandidateAction(config['model'])
        started = time.monotonic()
        deadline = started + args.wall_minutes*60
        torch.cuda.reset_peak_memory_stats()
        for condition in args.conditions:
            path = folder / condition / 'predictions.jsonl'
            rows = output[condition]
            done = {r['sequence_id'] for r in rows}
            for row in manifest['clips']:
                if row['id'] in done:
                    continue
                if time.monotonic() > deadline:
                    raise TimeoutError('Evaluation wall-time cap reached; completed predictions are resumable')
                features, cache = source.load(row['id'], host.device)
                colors = appearance(condition, tables, vertices, features, normalization['scale_m_per_second'])
                images = render_instance_colors(colors, cache)
                gray_images = render_colors(tables['gray'], cache)
                begin = time.monotonic()
                response = host.generate(images, prompt, max_new_tokens=config['evaluation']['max_new_tokens'])
                parsed = strict_label(response, manifest['action_labels'])
                result = {'sequence_id': row['id'], 'subject': row['subject'], 'action': row['action'],
                    'condition': condition, 'profile': args.profile, 'response': response, 'parsed_label': parsed,
                    'correct': parsed == row['action'], 'pixel_delta_rms': float((images-gray_images).square().mean().sqrt()),
                    'color_rms_from_gray': float((colors-tables['gray']).square().mean().sqrt()),
                    'valid_speed_people_frames': int(features['speed_valid'].sum()),
                    'people_frames': int(features['person_counts'].sum())}
                if args.candidates:
                    score = host.score_candidates(images, prompt, manifest['action_labels'])
                    result.update(candidate=score, candidate_prediction=score['prediction'])
                result['seconds'] = time.monotonic()-begin
                contact_sheet(images, folder/'previews'/condition/f'{row["id"]}.png')
                append(path, result)
                rows.append(result)
                atomic_json(folder/'status.json', {'condition': condition, 'completed': len(rows), 'expected': len(manifest['clips'])})
                print(f'{args.split}/{args.profile}/{condition}: {len(rows)}/{len(manifest["clips"])}', flush=True)
            output[condition] = rows
        summary = {'conditions': {name: summarize(rows, manifest['action_labels']) for name, rows in output.items()},
                   'paired_vs_gray': {name: paired_changes(output['gray'], rows, 'parsed_label') for name, rows in output.items() if name != 'gray'},
                   'split': manifest['split'], 'profile': args.profile, 'classes': len(manifest['action_labels']),
                   'complete': True, 'wall_seconds_this_session': time.monotonic()-started,
                   'peak_memory_gib': torch.cuda.max_memory_allocated()/2**30,
                   'test_evaluation': False, 'automatic_skeletonllm_resume': False}
        atomic_json(folder/'summary.json', summary)
        atomic_json(folder/'status.json', {'state': 'complete'})
        append(args.root/'experiments.jsonl', {'trial_id': folder.name, 'artifact_path': str(folder),
               'conditions': summary['conditions'], 'decision': 'inspect_validation_before_any_promotion'})
        host.assert_frozen()


if __name__ == '__main__':
    main()
