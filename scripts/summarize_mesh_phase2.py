"""Build a paired Phase2 report only from complete, validated prediction sets."""
import argparse
import json
from pathlib import Path

from motion_understanding.utils.mesh_experiment import atomic_json, file_hash
from run_mesh_accuracy import load_manifest, paired_changes, summarize
from run_mesh_phase2_instances import load_predictions


def read_complete(root, split, profile):
    manifest_path, manifest = load_manifest(root, split)
    folder = root/'phase2'/f'instances_{split}_{profile}_v1'
    contract = json.loads((folder/'contract.json').read_text())
    signature = contract['signature']
    if signature['manifest_sha256'] != file_hash(manifest_path):
        raise ValueError('Evaluation report manifest differs from its immutable contract')
    summary = json.loads((folder/'summary.json').read_text())
    if not summary['complete']:
        raise ValueError('Report requires completed evaluation')
    predictions = {condition: load_predictions(folder/condition/'predictions.jsonl', manifest,
        condition, profile, signature['candidate_scores']) for condition in signature['conditions']}
    if any(len(rows) != len(manifest['clips']) for rows in predictions.values()):
        raise ValueError('Refusing to report partial conditions as complete')
    actual = {name: summarize(rows, manifest['action_labels']) for name, rows in predictions.items()}
    if actual != summary['conditions']:
        raise ValueError('Saved summary disagrees with underlying predictions')
    return manifest, summary, predictions, folder


def class_changes(gray, changed):
    left = {row['sequence_id']: row for row in gray}
    if left.keys() != {row['sequence_id'] for row in changed}:
        raise ValueError('Class comparison requires identical clip IDs')
    changes = {}
    for row in changed:
        label = row['action']
        delta = int(row['correct'])-int(left[row['sequence_id']]['correct'])
        changes[label] = changes.get(label, 0)+delta
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--profile', choices=['direct', 'encoding'], default='direct')
    args = parser.parse_args()
    train, train_summary, train_rows, train_folder = read_complete(args.root, 'train_probe', args.profile)
    val, val_summary, val_rows, val_folder = read_complete(args.root, 'val', args.profile)
    if train['action_labels'] != val['action_labels'] or train_rows.keys() != val_rows.keys():
        raise ValueError('Report comparisons must have matched class sets and conditions')
    lines = [f'# Phase 2: {args.profile.title()} Appearance Comparison', '',
        'Frozen Qwen3.5-9B BF16, 48 seen classes, native mesh camera and geometry.',
        'The training probe is diagnostic; the validation set contains only four primary-subject clusters.',
        'No official test clips were evaluated. Confidence intervals do not correct for multiple variants.', '',
        '| Condition | Train / 96 | Validation / 240 | Delta vs Gray (pp) | Paired subject 95% CI (pp) |',
        '| --- | ---: | ---: | ---: | --- |']
    detail = {}
    for name, rows in val_rows.items():
        training = train_summary['conditions'][name]['free_generation']
        validation = val_summary['conditions'][name]['free_generation']
        paired = paired_changes(val_rows['gray'], rows, 'parsed_label')
        changes = class_changes(val_rows['gray'], rows)
        gains, losses = sum(delta > 0 for delta in changes.values()), sum(delta < 0 for delta in changes.values())
        detail[name] = {'training': training, 'validation': validation, 'paired': paired,
            'class_correct_count_changes': changes, 'improved_classes': gains, 'regressed_classes': losses,
            'heuristic_priority_gate': paired['delta'] >= .02 and gains >= 2,
            'not_automatic_promotion': True,
            'mean_pixel_delta_rms': sum(row['pixel_delta_rms'] for row in rows)/len(rows),
            'mean_color_rms_from_gray': sum(row['color_rms_from_gray'] for row in rows)/len(rows)}
        low, high = paired['ci95']
        lines.append(f'| {name} | {training["correct"]} ({100*training["accuracy"]:.2f}%) '
            f'| {validation["correct"]} ({100*validation["accuracy"]:.2f}%) '
            f'| {100*paired["delta"]:+.2f} | [{100*low:+.2f}, {100*high:+.2f}] |')
    lines.extend(['', '## Paired Changes', '',
        '| Condition | Wrong to Right | Right to Wrong | Changed Labels | Improved / Regressed Classes |',
        '| --- | ---: | ---: | ---: | ---: |'])
    for name, row in detail.items():
        paired = row['paired']
        lines.append(f'| {name} | {paired["incorrect_to_correct"]} | {paired["correct_to_incorrect"]} '
            f'| {paired["changed_predictions"]} | {row["improved_classes"]} / {row["regressed_classes"]} |')
    lines.extend(['', '## Protocol And Limitations', '',
        '- Gray and both static checkpoints were rerun with every protocol; old test accuracy is not a control.',
        '- Approximate anatomical bands are canonical-coordinate regions, not verified anatomical labels.',
        '- Speed uses associated NTU track IDs, real sampled time gaps, train-only normalization and Gray fallback.',
        '- All clips, including interactions and missing detections, remain in Direct accuracy.',
        '- Full48 candidate enumeration was omitted for runtime; tiny-set candidate diagnostics are separate.',
        '- Small class deltas are noisy: one validation clip is 20 percentage points within a class.',
        '- Phase0/Phase2 Gray absolute reproduction differences require the replay audit before promotion.', '',
        f'Train artifact: `{train_folder}`', f'Validation artifact: `{val_folder}`',
        f'Train wall: {train_summary["wall_seconds_this_session"]:.3f} seconds; '
        f'validation wall: {val_summary["wall_seconds_this_session"]:.3f} seconds.',
        f'Peak allocated memory: {max(train_summary["peak_memory_gib"], val_summary["peak_memory_gib"]):.3f} GiB.', ''])
    output = args.root/f'phase2_{args.profile}_report'
    atomic_json(output.with_suffix('.json'), {'profile': args.profile, 'conditions': detail,
        'test_evaluation': False, 'promotion': 'pending_replay_audit_and_explicit_decision',
        'inputs': {'train_summary_sha256': file_hash(train_folder/'summary.json'),
                   'val_summary_sha256': file_hash(val_folder/'summary.json')}})
    output.with_suffix('.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:16]))


if __name__ == '__main__':
    main()
