"""Reconcile measured runtime without treating missing records as zero GPU cost."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from motion_understanding.utils.mesh_experiment import atomic_json


def reconcile(root):
    root = Path(root)
    rows = []

    def add(path, seconds, scope='job_wall', note=None):
        rows.append({'artifact': str(path.relative_to(root)), 'seconds': float(seconds),
                     'measurement_scope': scope, 'note': note})

    queue = json.loads((root/'queue_status.json').read_text())
    add(root/'queue_status.json', queue['finished_at']-queue['started_at'],
        note='Includes initial pilot, 10-step tests and Phase0; do not sum their children again.')
    for trial in ('per_clip_seed0_steps200', 'shared_seed0_steps200'):
        path = root/'phase1'/trial/'COMPLETED.json'
        add(path, json.loads(path.read_text())['wall_seconds'])
    for pattern in (
        'phase1/per_clip_seed1_steps200_curves_v2/controls/summary.json',
        'phase1/per_clip_seed1_steps200_curves_v2/curves/*/summary.json',
        'phase1/per_clip_seed1_steps200_curves_v2/final_measurements_v2/summary.json',
        'phase1/full48_v1/summary.json', 'phase1/matched8_v1/summary.json',
        'phase2/*/summary.json', 'motion_rasters_v2/*_summary.json',
        'audits/qwen*precision*/result.json', 'audits/qwen_true_fp32_vision_v1/result.json',
        'audits/phase2_occlusion_v1/result.json', 'audits/foreground_host_v1/result.json',
        'phase4/targets_rgb_foreground_v1/COMPLETED.json',
        'phase4/static_*_train_seed*_v1/COMPLETED.json',
        'phase4/eval_*_direct*_v1/summary.json',
        'phase4/candidate_*_v1/summary.json',
    ):
        for path in sorted(root.glob(pattern)):
            value = json.loads(path.read_text())
            seconds = value.get('wall_seconds', value.get('wall_seconds_this_session'))
            if seconds is not None:
                add(path, seconds)
    for folder in (
        'phase0/candidate_probe_json_v2',
        'phase1/per_clip_seed0_steps200/evaluation_json_v1',
        'phase1/shared_seed0_steps200/evaluation_json_v1',
    ):
        paths = sorted((root/folder).glob('*/predictions.jsonl'))
        if paths:
            seconds = sum(json.loads(line)['seconds'] for path in paths
                          for line in path.read_text().splitlines())
            add(root/folder, seconds, 'summed_inference_only',
                'Excludes startup, rendering and reporting overhead.')
    artifacts = [row['artifact'] for row in rows]
    if len(artifacts) != len(set(artifacts)):
        raise ValueError('Duplicate runtime source would double count GPU work')
    unknown = [
        {'trial': 'per_clip_seed1_steps200_curves_v2 training',
         'reason': 'Training completed but failure during final evaluation prevented wall-time summary.'},
        {'trial': 'gradient_modes_v2', 'reason': 'No wall-time field in audit result.'},
        {'trial': 'initial raster failure', 'reason': 'Stopped shading-parity attempt did not record duration.'},
        {'trial': 'qwen_weight_offload_v1/v2',
         'reason': 'Failed bounded audits; only first v2 inference (139.651 s) was timed, not complete attempts.'},
        {'trial': 'model-load and unrecorded reporting overhead',
         'reason': 'Some per-condition timers begin after model loading.'},
    ]
    return {'updated_at': datetime.now(timezone.utc).isoformat(), 'authorized_gpu': [0, 1],
            'cap_gpu_hours': 24, 'configuration_cap': 8,
            'configuration_interventions': ['per_clip_surface_table', 'anatomical_bands',
                'left_right', 'speed', 'temporal_hue', 'encoding_aware_prompt',
                'rgb_feature_distillation', 'nll_plus_rgb_feature'],
            'configuration_controls_excluded': ['gray', 'static100', 'static1000',
                'shared_coordinate_mlp', 'retrained_nll'],
            'configuration_count_note': 'Seed repeats, timing subsets and integrity audits are not new algorithm variants.',
            'measured_seconds_lower_bound': sum(row['seconds'] for row in rows),
            'measured_gpu_job_hours_lower_bound': sum(row['seconds'] for row in rows)/3600,
            'runtime_records': rows, 'unmeasured_runtime': unknown,
            'idle_gpu_waits_counted': False, 'complete_gpu_time_accounting': False,
            'test_evaluation': False, 'automatic_skeletonllm_resume': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    args = parser.parse_args()
    result = reconcile(args.root)
    atomic_json(args.root/'budget_ledger.json', result)
    print(json.dumps({key: value for key, value in result.items() if key != 'runtime_records'}, indent=2))


if __name__ == '__main__':
    main()
