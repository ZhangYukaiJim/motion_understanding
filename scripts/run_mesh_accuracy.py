"""Run train/validation-only diagnostics under an explicit GPU and time budget."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch

from motion_understanding.models.mesh_appearance import StaticMeshAppearance
from motion_understanding.models.qwen_candidate_action import CANDIDATE_FORMAT, QwenCandidateAction, evaluation_checkpoint_state
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, fingerprint, immutable_json
from prepare_mesh_accuracy import code_provenance, direct_prompt
from evaluate_mesh_appearance import strict_label, paired_subject_interval
from run_mesh_appearance_demo import demo_gpu_lease

ROOT = Path(__file__).resolve().parents[1]


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        handle.write(json.dumps(row) + '\n')


def load_manifest(root, name):
    path = root / 'manifests' / f'{name}.json'
    manifest = json.loads(path.read_text())
    if manifest.get('official_test_used') is not False or manifest['split'] not in ('train', 'val'):
        raise ValueError('Only frozen training/validation manifests are authorized')
    ids = [row['id'] for row in manifest['clips']]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate clip IDs')
    return path, manifest


class ReadOnlyRasters(torch.utils.data.Dataset):
    def __init__(self, baseline, manifest, device='cpu'):
        self.root, self.records, self.labels, self.device = Path(baseline), manifest['clips'], manifest['action_labels'], device
        expected = fingerprint(json.loads((self.root / 'raster_contract.json').read_text()))
        for row in self.records:
            path = self.root / 'raster' / f'{row["id"]}.npz'
            meta = json.loads(path.with_suffix('.json').read_text())
            if meta['contract_id'] != expected or meta['sha256'] != file_hash(path):
                raise ValueError(f'Invalid read-only baseline cache: {row["id"]}')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with np.load(self.root / 'raster' / f'{row["id"]}.npz', allow_pickle=False) as data:
            cache = {key: torch.from_numpy(data[key].copy()).to(self.device) for key in data.files}
        return {'record': row, 'cache': cache}


def summarize(records, labels):
    result = {'clips': len(records), 'free_generation': {}, 'candidate_likelihood': {}}
    for key, prediction in [('free_generation', 'parsed_label'), ('candidate_likelihood', 'candidate_prediction')]:
        selected = [row for row in records if prediction in row]
        if not selected:
            result[key] = None
            continue
        per_class = {}
        confusion = defaultdict(Counter)
        for label in labels:
            group = [r for r in selected if r['action'] == label]
            per_class[label] = {'correct': sum(r[prediction] == label for r in group), 'total': len(group)}
        for row in selected:
            confusion[row['action']][row[prediction] or 'unparsed'] += 1
        correct = sum(r[prediction] == r['action'] for r in selected)
        result[key] = {'correct': correct, 'total': len(selected), 'accuracy': correct / len(selected),
                       'per_class': per_class, 'confusion': dict(confusion)}
    return result


def paired_changes(gray, changed, prediction):
    left = {r['sequence_id']: r for r in gray if prediction in r}
    right = {r['sequence_id']: r for r in changed if prediction in r}
    if not left:
        return None
    if left.keys() != right.keys():
        raise ValueError('Paired diagnostics require identical clip IDs')
    pairs = [(left[name], right[name]) for name in left]
    a = [{**x, 'correct': x[prediction] == x['action']} for x, _ in pairs]
    b = [{**y, 'correct': y[prediction] == y['action']} for _, y in pairs]
    return {'changed_predictions': sum(x[prediction] != y[prediction] for x, y in pairs),
            'correct_to_incorrect': sum(x['correct'] and not y['correct'] for x, y in zip(a, b)),
            'incorrect_to_correct': sum(not x['correct'] and y['correct'] for x, y in zip(a, b)),
            **paired_subject_interval(a, b)}


def controls(config):
    root = Path(config['baseline_root'])
    with np.load(root / 'topology.npz') as topology:
        vertices, faces = topology['vertices'].copy(), topology['faces'].copy()
    models, metadata = {}, {}
    model = StaticMeshAppearance(vertices, faces, **config['appearance']).cuda()
    models['gray'] = model.gray.expand(len(vertices), 3).detach()
    metadata['gray'] = {'checkpoint_sha256': None, 'step': None}
    for name, key in [('static100', 'selected_checkpoint'), ('static1000', 'final_checkpoint')]:
        path = Path(config[key])
        payload = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict({k.removeprefix('appearance.'): v for k, v in payload['state_dict'].items()}, strict=True)
        models[name] = model().detach().clone()
        metadata[name] = {'checkpoint_sha256': file_hash(path), 'step': payload['global_step']}
    return models, metadata, vertices, faces


def evaluate(config, host, name, colors, metadata, provenance, deadline, candidates=False, generate=True, suffix='', trial_name=None):
    root = Path(config['output_root'])
    manifest_path, manifest = load_manifest(root, name)
    dataset = ReadOnlyRasters(config['baseline_root'], manifest, 'cuda:0')
    prompt = direct_prompt(manifest['action_labels'])
    trial = trial_name or f'{name}{suffix}'
    folder = root / 'phase0' / trial
    contract = {'config': config, 'prompt': prompt, 'manifest_sha256': file_hash(manifest_path), 'controls': metadata,
                'seed': config['seed'], 'candidate_likelihood': candidates, 'free_generation': generate,
                'command': shlex.join([sys.executable, *sys.argv]), 'provenance': provenance,
                'candidate_format': CANDIDATE_FORMAT if candidates else None,
                'model': config['model']}
    immutable_json(folder / 'contract.json', contract)
    outputs = {}
    for condition, table in colors.items():
        records = []
        path = folder / condition / 'predictions.jsonl'
        if path.exists():
            lines = path.read_text().splitlines(keepends=True)
            if lines and not lines[-1].endswith('\n'):
                raise ValueError('Partial record tail; inspect before resuming')
            records = [json.loads(line) for line in lines]
        done = {r['sequence_id'] for r in records}
        if not done <= {r['id'] for r in manifest['clips']} or len(done) != len(records):
            raise ValueError('Invalid resumed prediction IDs')
        torch.cuda.reset_peak_memory_stats()
        for index in range(len(dataset)):
            if time.monotonic() >= deadline:
                raise TimeoutError('Diagnostic GPU-time cap reached')
            row = dataset.records[index]
            if row['id'] in done:
                continue
            batch = dataset[index]
            with torch.no_grad():
                images = render_colors(table, batch['cache'])
            started = time.monotonic()
            record = {'sequence_id': row['id'], 'action': row['action'], 'subject': row['subject'], 'condition': condition}
            if generate:
                response = host.generate(images, prompt, max_new_tokens=config['evaluation']['max_new_tokens'])
                parsed = strict_label(response, manifest['action_labels'])
                record.update(response=response, parsed_label=parsed, correct=parsed == row['action'],
                              generation_seconds=time.monotonic() - started)
            if candidates:
                scored_at = time.monotonic()
                score = host.score_candidates(images, prompt, manifest['action_labels'])
                record.update(candidate_prediction=score['prediction'], candidate=score,
                              candidate_seconds=time.monotonic() - scored_at)
            record.update(seconds=time.monotonic() - started, peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30)
            append(path, record)
            records.append(record)
            atomic_json(folder / condition / 'status.json', {'state': 'running', 'completed': len(records), 'expected': len(dataset)})
            print(f'{trial}/{condition}: {len(records)}/{len(dataset)}', flush=True)
        outputs[condition] = records
        atomic_json(folder / condition / 'status.json', {'state': 'complete', 'completed': len(records), 'expected': len(dataset)})
    summary = {'trial_id': trial, 'split': manifest['split'], 'diagnostic_only': manifest['split'] == 'train',
               'conditions': {key: summarize(value, manifest['action_labels']) for key, value in outputs.items()},
               'paired_vs_gray': {key: {p: paired_changes(outputs['gray'], value, p) for p in ('parsed_label', 'candidate_prediction')}
                                  for key, value in outputs.items() if key != 'gray'}, 'complete': True}
    atomic_json(folder / 'summary.json', summary)
    append(root / 'experiments.jsonl', {**summary, 'decision': 'diagnostic_only_no_test_promotion', 'artifact_path': str(folder)})
    return summary


def train_diagnostic(config, host, vertices, faces, kind, steps, seed, deadline, provenance,
                     decision='timing_pilot_only_not_overfit_success'):
    import lightning as L
    from lightning.pytorch.loggers import CSVLogger
    from torchdata.stateful_dataloader import StatefulDataLoader
    from motion_understanding.data.datasets.ntu_mesh_sequence import single_clip_collate
    from motion_understanding.lightning.mesh_overfit_module import MeshOverfitModule, OptimizerBoundaryCheckpoint
    L.seed_everything(seed, workers=True)
    root = Path(config['output_root'])
    path, manifest = load_manifest(root, 'tiny')
    dataset = ReadOnlyRasters(config['baseline_root'], manifest)
    folder = root / 'phase1' / f'{kind}_seed{seed}_steps{steps}'
    if (folder / 'COMPLETED.json').exists():
        existing = json.loads((folder / 'contract.json').read_text())
        expected = {'kind': kind, 'steps': steps, 'seed': seed, 'manifest_sha256': file_hash(path)}
        for key, value in expected.items():
            if existing.get(key) != value:
                raise ValueError(f'Completed diagnostic contract mismatch for {folder}: {key}')
        return json.loads((folder / 'COMPLETED.json').read_text())
    contract = {'config': config, 'kind': kind, 'steps': steps, 'seed': seed, 'manifest_sha256': file_hash(path),
                'provenance': provenance, 'command': shlex.join([sys.executable, *sys.argv]),
                'training_prompt': __import__('motion_understanding.models.frozen_qwen_action', fromlist=['action_prompt']).action_prompt(manifest['action_labels']),
                'diagnostic_identity_lookup': kind == 'per_clip'}
    immutable_json(folder / 'contract.json', contract)
    module = MeshOverfitModule(vertices, faces, host, manifest['action_labels'], [r['id'] for r in manifest['clips']],
                              config, kind, fingerprint(contract), folder, deadline)
    parameters = sum(p.numel() for p in module.appearance.parameters())
    initial = {k: v.detach().cpu().clone() for k, v in module.appearance.state_dict().items()}
    # The manifest is hash-ranked and class-balanced before it reaches the
    # loader. Fixed order makes mid-accumulation resume exact across versions.
    loader = StatefulDataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                               collate_fn=single_clip_collate)
    checkpoint = OptimizerBoundaryCheckpoint(dirpath=folder / 'checkpoints', every_n_train_steps=5, save_last=True, save_top_k=1)
    trainer = L.Trainer(accelerator='gpu', devices=[0], precision='32-true', max_steps=steps, max_epochs=-1,
                        accumulate_grad_batches=config['training']['accumulation'], gradient_clip_val=1.0,
                        callbacks=[checkpoint], logger=CSVLogger(folder, name='metrics'), log_every_n_steps=1,
                        enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    last = folder / 'checkpoints/last.ckpt'
    trainer.fit(module, loader, ckpt_path=str(last) if last.exists() else None)
    path = folder / 'final.ckpt'
    trainer.save_checkpoint(path)
    elapsed = time.monotonic() - started
    update = sum(float((v.detach().cpu().float() - initial[k].float()).square().sum()) for k, v in module.appearance.state_dict().items()) ** .5
    result = {'trial_id': folder.name, 'steps': trainer.global_step, 'seed': seed, 'kind': kind, 'trainable_parameters': parameters,
              'wall_seconds': elapsed, 'seconds_per_optimizer_step': elapsed / steps,
              'peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30, 'state_update_l2': update,
              'checkpoint': str(path), 'checkpoint_sha256': file_hash(path), 'last_metrics': module.last_metrics,
              'diagnostic_only': True, 'decision': decision}
    atomic_json(folder / 'COMPLETED.json', result)
    append(root / 'experiments.jsonl', result)
    host.assert_frozen()
    return result


def directional_probe(config, host, colors, deadline):
    root = Path(config['output_root'])
    _, manifest = load_manifest(root, 'tiny')
    batch = ReadOnlyRasters(config['baseline_root'], manifest, 'cuda:0')[0]
    neutral = colors.detach().clone().requires_grad_(True)
    images = render_colors(neutral, batch['cache'])
    loss = host.loss(images, batch['record']['action'], manifest['action_labels'])
    gradient, = torch.autograd.grad(loss, neutral)
    if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
        raise RuntimeError('Real VLM appearance directional probe has no finite gradient')
    direction = gradient / gradient.abs().max()
    derivative = float((gradient * direction).sum())
    rows = []
    with torch.no_grad(), evaluation_checkpoint_state(host.checkpoint_layers):
        for epsilon in (.002, .01, .05):
            if time.monotonic() >= deadline:
                raise TimeoutError('GPU budget exhausted during directional probe')
            high = host.loss(render_colors(neutral + epsilon * direction, batch['cache']), batch['record']['action'], manifest['action_labels'])
            low = host.loss(render_colors(neutral - epsilon * direction, batch['cache']), batch['record']['action'], manifest['action_labels'])
            rows.append({'epsilon': epsilon, 'loss_plus': float(high), 'loss_minus': float(low),
                         'central_difference': float((high-low)/(2*epsilon)), 'autograd_directional_derivative': derivative})
    host.assert_frozen()
    result = {'sequence_id': batch['record']['id'], 'train_only': True, 'loss': float(loss.detach()),
              'gradient_norm': float(gradient.norm()), 'bf16_quantization_caution': True, 'perturbations': rows}
    atomic_json(root / 'directional_probe.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--stage', choices=['pilot', 'phase0', 'candidate_probe'], required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', action='append', type=int, default=[])
    parser.add_argument('--wall-minutes', type=float, default=60)
    args = parser.parse_args()
    if not 0 < args.wall_minutes <= 60:
        raise ValueError('Initial diagnostics are capped at 60 minutes until total budget confirmation')
    config = json.loads((args.root / 'config.json').read_text())
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    torch.set_num_threads(4)
    torch.manual_seed(config['seed'])
    provenance = code_provenance()
    started = time.monotonic()
    deadline = started + args.wall_minutes * 60
    runtime = {**config, 'physical_gpu': args.gpu}
    state = {'state': 'running', 'stage': args.stage, 'physical_gpu': args.gpu,
             'wall_minutes_cap': args.wall_minutes, 'started_at': datetime.now(timezone.utc).isoformat()}
    atomic_json(args.root / 'status.json', state)
    try:
        with demo_gpu_lease(runtime, args.allow_gpu_pid):
            colors, metadata, vertices, faces = controls(config)
            host = QwenCandidateAction(config['model'])
            if args.stage == 'pilot':
                evaluation = evaluate(config, host, 'pilot20', colors, metadata, provenance, deadline)
                directional_probe(config, host, colors['gray'], deadline)
                training = []
                for kind in ('per_clip', 'shared'):
                    training.append(train_diagnostic(config, host, vertices, faces, kind, 10, 0, deadline, provenance))
                    gc.collect()
                    torch.cuda.empty_cache()
                auxiliary = evaluate(config, host, 'candidate_probe', colors, metadata, provenance, deadline, candidates=True)
                atomic_json(args.root / 'pilot_summary.json', {'evaluation': evaluation, 'training': training, 'auxiliary': auxiliary,
                            'wall_seconds': time.monotonic() - started, 'next': 'Phase 0 full probes; Phase 1 200-step/two-seed runs require budget confirmation'})
            elif args.stage == 'phase0':
                for name in ('train_probe', 'val'):
                    evaluate(config, host, name, colors, metadata, provenance, deadline)
            else:
                evaluate(config, host, 'candidate_probe', colors, metadata, provenance, deadline,
                         candidates=True, generate=False, trial_name='candidate_probe_json_v2')
        state.update(state='complete', wall_seconds=time.monotonic() - started)
    except Exception as exc:
        state.update(state='failed', error=str(exc), error_type=type(exc).__name__, wall_seconds=time.monotonic() - started)
        raise
    finally:
        atomic_json(args.root / 'status.json', state)


if __name__ == '__main__':
    main()
