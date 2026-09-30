"""Publish current appearance status/results into a separate static report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data_preprocessing/scripts'))
from run_ntu_rgbd_demo import build_prompt, CONDITION_CONTEXT
from motion_understanding.models.frozen_qwen_action import MESH_CONTEXT, action_prompt
from motion_understanding.utils.mesh_experiment import atomic_json, load_config


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def report(config):
    root = Path(config['output_root'])
    folder = root / 'report'
    folder.mkdir(exist_ok=True)
    train = read(root / 'manifests/train.json', {'clips': [], 'action_labels': []})
    val = read(root / 'manifests/val.json', {'clips': []})
    test = read(Path(config['data']['test_manifest']), {'action_labels': []})
    active_demo = read(root / 'active_demo.json', None)
    active_evaluation = read(root / 'active_evaluation.json', None)
    handoff = read(root / 'priority_handoff.json', None)
    diagnostics = read(root / 'appearance_diagnostics.json', None)
    summaries = [read(path, {}) for path in sorted(root.glob('benchmark/*/*/*/summary.json'))]
    checkpoint_metadata = {
        item['checkpoint_sha256']: {'checkpoint_step': item['step'],
            'checkpoint_selection': 'validation_selected' if name == 'selected' else 'final_training_checkpoint'}
        for name, item in (diagnostics or {}).items()
        if name in ('selected', 'final')
    }
    for summary in summaries:
        summary.update(checkpoint_metadata.get(summary['contract']['checkpoint_sha256'], {}))
    media = []
    for path in sorted(root.glob('benchmark/*/*/*/*/predictions.jsonl')):
        for line in path.read_text().splitlines(keepends=True):
            if not line.endswith('\n'):
                break
            row = json.loads(line)
            if row.get('video'):
                media.append({'id': row['sequence_id'], 'condition': row['condition'], 'action': row['action'],
                              'prediction': row['parsed_label'], 'video': row['video'],
                              'profile': path.parent.parent.name,
                              'scope': path.parent.parent.parent.name,
                              'checkpoint': path.parent.parent.parent.parent.name})
    unique = {(row['id'], row['condition'], row['profile'], row['checkpoint'], row['scope']): row for row in media}
    progress = []
    for path in sorted(root.glob('benchmark/*/*/*/*/status.json')):
        item = read(path, {})
        item.update(condition=path.parent.name, profile=path.parent.parent.name, scope=path.parent.parent.parent.name)
        progress.append(item)
    display = read(root / 'display_media.json', None)
    prompts = [{'name': 'Training: direct, 48 seen classes', 'text': action_prompt(train['action_labels'])}]
    for profile in ('direct', 'fewshot'):
        text = build_prompt(condition='mesh_only', action_labels=test['action_labels'], fewshot=profile == 'fewshot', cot=False)
        prompts.append({'name': f'Test: {profile}', 'text': text.replace(CONDITION_CONTEXT['mesh_only'], MESH_CONTEXT)})
    data = {'pipeline': read(root / 'pipeline_status.json', {'state': 'pending'}),
            'error': read(root / 'pipeline_error.json', {}).get('error', ''),
            'counts': {'train': len(train['clips']), 'val': len(val['clips']),
                       'prepared': len(list(root.glob('poses/*/clip.json'))), 'rasters': len(list(root.glob('raster/*.json')))},
            'training': [{'name': name, **read(root / f'runs/{name}/status.json', {'state': 'pending'})} for name in ('warmup', 'pilot')],
            'summaries': summaries, 'media': list(unique.values()), 'prompts': prompts,
            'active_demo': active_demo, 'active_evaluation': active_evaluation,
            'handoff': handoff, 'evaluation_progress': progress,
            'display': display}
    atomic_json(folder / 'data.json', data)
    shutil.copyfile(ROOT / 'data_preprocessing/templates/mesh_appearance.html', folder / 'index.html')
    return folder / 'index.html'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    while True:
        print(report(config), flush=True)
        if not args.watch:
            break
        time.sleep(30)
