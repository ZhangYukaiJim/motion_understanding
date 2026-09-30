"""Matched training-only measurements shared by Phase 1 runners and supplements."""
from pathlib import Path
import time

import lightning as L
from PIL import Image
import torch

from evaluate_mesh_appearance import strict_label
from prepare_mesh_accuracy import direct_prompt
from motion_understanding.models.frozen_qwen_action import action_prompt
from motion_understanding.models.qwen_candidate_action import evaluation_checkpoint_state
from motion_understanding.rendering.fixed_mesh import render_colors
from motion_understanding.utils.mesh_experiment import atomic_json
from run_mesh_accuracy import append, paired_changes, summarize


def color_statistics(colors, gray):
    residual = colors.detach().float() - gray
    return {'min': float(colors.min()), 'max': float(colors.max()),
            'channel_mean': colors.mean(0).tolist(), 'spatial_std': colors.std(0).tolist(),
            'gray_residual_rms': float(residual.square().mean().sqrt())}


def contact_sheet(images, output):
    indices = torch.linspace(0, len(images) - 1, 4).round().long().tolist()
    array = (images[indices].detach().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    height, width = array.shape[1:3]
    canvas = Image.new('RGB', (width * 2, height * 2))
    for index, frame in enumerate(array):
        canvas.paste(Image.fromarray(frame), ((index % 2) * width, (index // 2) * height))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


@torch.no_grad()
def measure(host, dataset, labels, providers, output, gray, max_new_tokens=192,
            candidates=False, raw_generation=False, deadline=float('inf'), previews=False,
            prompt_mode='direct_json'):
    """Always score the same clips; no identity lookups outside the train fixture."""
    output = Path(output)
    if (output / 'summary.json').exists():
        raise RuntimeError(f'Measurement already exists: {output}')
    if prompt_mode not in ('direct_json', 'training'):
        raise ValueError('Unknown Phase 1 evaluation prompt mode')
    if prompt_mode == 'training' and candidates:
        raise ValueError('Training-prompt generation does not use JSON candidate scoring')
    prompt = action_prompt(labels) if prompt_mode == 'training' else direct_prompt(labels)
    gray = gray.detach().to(host.device)
    records = {}
    started = time.monotonic()
    with evaluation_checkpoint_state(host.checkpoint_layers):
        for condition, provider in providers.items():
            rows = []
            for index in range(len(dataset)):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Phase 1 measurement budget exhausted')
                batch = dataset[index]
                row = batch['record']
                cache = {key: value.to(host.device) for key, value in batch['cache'].items()}
                colors = provider(row).detach().to(host.device)
                images = render_colors(colors, cache)
                neutral_images = render_colors(gray, cache)
                begin = time.monotonic()
                with evaluation_checkpoint_state(host.checkpoint_layers):
                    loss = float(host.loss(images, row['action'], labels))
                    response = host.generate(images, prompt, max_new_tokens=max_new_tokens)
                parsed = (next((label for label in labels if label.casefold() == response.strip().casefold()), None)
                          if prompt_mode == 'training' else strict_label(response, labels))
                foreground = neutral_images.abs().sum(1, keepdim=True).expand_as(images) > 0
                if not foreground.any():
                    raise ValueError(f'Empty mesh foreground: {row["id"]}')
                delta = images - neutral_images
                record = {'sequence_id': row['id'], 'action': row['action'], 'subject': row['subject'],
                          'condition': condition, 'target_nll': loss, 'response': response,
                          'parsed_label': parsed, 'correct': parsed == row['action'],
                          'color': color_statistics(colors, gray),
                          'pixel_delta_rms': float(delta.square().mean().sqrt()),
                          'foreground_pixel_delta_rms': float(delta[foreground].square().mean().sqrt()),
                          'prompt_mode': prompt_mode}
                if candidates:
                    scored = host.score_candidates(images, prompt, labels)
                    record.update(candidate_prediction=scored['prediction'], candidate=scored)
                    # Training loss asks for raw labels, unlike the Direct JSON metric.
                    with evaluation_checkpoint_state(host.checkpoint_layers):
                        prefix = host.inputs(images, action_prompt(labels))
                        raw_scores = {label: float(host.answer_score(prefix, label)[0]) for label in labels}
                    record.update(raw_candidate_scores=raw_scores,
                                  raw_candidate_prediction=max(raw_scores, key=raw_scores.get))
                if raw_generation:
                    raw = host.generate(images, action_prompt(labels), max_new_tokens=32)
                    record.update(raw_response=raw, raw_prediction=strict_label(raw, labels))
                if previews:
                    contact_sheet(images, output / 'previews' / condition / f'{row["id"]}.png')
                record['seconds'] = time.monotonic() - begin
                append(output / condition / 'predictions.jsonl', record)
                rows.append(record)
            records[condition] = rows
            atomic_json(output / 'status.json', {'state': 'running', 'condition_completed': condition})
    summary = {'conditions': {name: {**summarize(rows, labels),
                    'matched_mean_target_nll': sum(r['target_nll'] for r in rows) / len(rows),
                    'raw_generation_accuracy': (sum(r.get('raw_prediction') == r['action'] for r in rows) / len(rows)
                                                if raw_generation else None),
                    'raw_candidate_accuracy': (sum(r.get('raw_candidate_prediction') == r['action'] for r in rows) / len(rows)
                                               if candidates else None)} for name, rows in records.items()},
               'training_only': True, 'classes': len(labels), 'clips': len(dataset),
               'prompt_mode': prompt_mode, 'evaluation_prompt': prompt,
               'training_prompt': action_prompt(labels), 'prompt_matches_training': prompt == action_prompt(labels),
               'wall_seconds': time.monotonic() - started, 'complete': True}
    if 'gray' in records:
        summary['paired_vs_gray'] = {name: paired_changes(records['gray'], rows, 'parsed_label')
                                    for name, rows in records.items() if name != 'gray'}
    atomic_json(output / 'summary.json', summary)
    atomic_json(output / 'status.json', {'state': 'complete'})
    host.assert_frozen()
    return summary


class TrainingProbe(L.Callback):
    """Measure only on complete optimizer boundaries; do not change training order."""
    def __init__(self, dataset, output, every=25, deadline=float('inf'), prompt_mode='direct_json'):
        self.dataset, self.output, self.every, self.deadline = dataset, Path(output), every, deadline
        self.prompt_mode = prompt_mode
        self.last_step = -1

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        step = trainer.global_step
        if module.window or not step or step % self.every or step == self.last_step:
            return
        self.last_step = step
        directory = self.output / f'step{step:04d}'
        if (directory / 'summary.json').exists():
            return
        directory.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(directory / 'appearance.ckpt')
        saved_modes = [layer.training for layer in module.host.checkpoint_layers]
        was_training = module.appearance.training
        module.appearance.eval()
        gray = torch.tensor(module.config['appearance']['gray'], device=module.device)
        if module.kind == 'per_clip':
            vertex_count = len(module.appearance.vertex_cells)
        elif module.kind == 'per_vertex':
            vertex_count = module.appearance.vertex_count
        else:
            vertex_count = len(module.appearance.coordinates)
        gray = gray.expand(vertex_count, 3)
        try:
            summary = measure(module.host, self.dataset, module.labels,
                              {'learned': lambda row: module.colors(row['id'])}, directory, gray,
                              deadline=self.deadline, prompt_mode=self.prompt_mode,
                              max_new_tokens=32 if self.prompt_mode == 'training' else 192)
            print(f'FIXED_PROBE step={step}: {summary["conditions"]["learned"]["free_generation"]["accuracy"]:.4f}', flush=True)
        finally:
            module.appearance.train(was_training)
            for layer, state in zip(module.host.checkpoint_layers, saved_modes):
                layer.training = state
