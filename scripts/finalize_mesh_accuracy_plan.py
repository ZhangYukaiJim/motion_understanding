"""Validate the adaptive mesh-appearance plan and render its final report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from motion_understanding.utils.mesh_experiment import atomic_json, file_hash


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def direct_count(summary: dict, condition: str) -> tuple[int, int]:
    value = summary['conditions'][condition]['free_generation']
    return int(value['correct']), int(value['total'])


def candidate_count(summary: dict, condition: str) -> tuple[int, int]:
    value = summary['conditions'][condition]['candidate_likelihood']
    return int(value['correct']), int(value['total'])


def percent(pair: tuple[int, int]) -> str:
    correct, total = pair
    return f'{correct}/{total} ({100 * correct / total:.2f}%)'


def required_artifacts(root: Path) -> dict[str, Path]:
    return {
        'plan': root / 'plan.md',
        'phase0_report': root / 'phase0_report.md',
        'phase0_train': root / 'phase0/train_probe/summary.json',
        'phase0_val': root / 'phase0/val/summary.json',
        'phase0_candidate': root / 'phase0/candidate_probe_json_v2/summary.json',
        'phase1_report': root / 'phase1_report.md',
        'phase1_matched8': root / 'phase1/matched8_v1/summary.json',
        'phase1_full48': root / 'phase1/full48_v1/summary.json',
        'phase2_direct_report': root / 'phase2_direct_report.md',
        'phase2_train': root / 'phase2/instances_train_probe_direct_v1/summary.json',
        'phase2_val': root / 'phase2/instances_val_direct_v1/summary.json',
        'phase2_prompt_report': root / 'phase2_encoding_report.md',
        'phase2_prompt_train': root / 'phase2/instances_train_probe_encoding_v1/summary.json',
        'phase2_prompt_val': root / 'phase2/instances_val_encoding_v1/summary.json',
        'phase2_input_audit': root / 'audits/phase2_inputs_v1/result.json',
        'phase2_occlusion_audit': root / 'audits/phase2_occlusion_v1/result.json',
        'gray_replay_audit': root / 'audits/gray_replay_v1/result.json',
        'processor_gradient_audit': root / 'audits/processor_fp32_v1/result.json',
        'vision_precision_audit': root / 'audits/qwen_true_fp32_vision_v1/result.json',
        'feature_host_audit': root / 'audits/foreground_host_v1/result.json',
        'rgb_targets': root / 'phase4/targets_rgb_foreground_v1/COMPLETED.json',
        'phase4_report': root / 'phase4_objective_report.md',
        'phase4_train_seed0': root / 'phase4/eval_train_probe_direct_v1/summary.json',
        'phase4_val_seed0': root / 'phase4/eval_val_direct_v1/summary.json',
        'phase4_train_seed1': root / 'phase4/eval_train_probe_direct_combined_seed1_v1/summary.json',
        'phase4_val_seed1': root / 'phase4/eval_val_direct_combined_seed1_v1/summary.json',
        'candidate_combined': root / 'phase4/candidate_val_one_per_class_combined_seeds_v1/summary.json',
        'candidate_objectives': root / 'phase4/candidate_val_one_per_class_seed0_objectives_v1/summary.json',
        'appearance_audit': root / 'phase4/appearance_audit_v1/summary.json',
        'budget': root / 'budget_ledger.json',
        'decision_log': root / 'decision_log.md',
        'manual_pause': root / 'skeletonllm_manual_pause.json',
        'final_mesh_tests': root / 'final_mesh_tests.log',
    }


def validate_completion(root: Path, source_plan: Path) -> tuple[dict, dict[str, dict]]:
    artifacts = required_artifacts(root)
    evidence = {}
    for name, path in artifacts.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        evidence[name] = {'path': str(path), 'sha256': file_hash(path)}
    if file_hash(artifacts['plan']) != file_hash(source_plan):
        raise ValueError('Active plan copy differs from the repository plan')

    json_names = [name for name, path in artifacts.items() if path.suffix == '.json']
    payloads = {name: read_json(artifacts[name]) for name in json_names}
    for name in ('phase0_train', 'phase0_val', 'phase0_candidate',
                 'phase1_matched8', 'phase1_full48',
                 'phase2_train', 'phase2_val', 'phase2_prompt_train', 'phase2_prompt_val',
                 'phase2_input_audit', 'phase2_occlusion_audit', 'gray_replay_audit',
                 'feature_host_audit', 'rgb_targets', 'phase4_train_seed0', 'phase4_val_seed0',
                 'phase4_train_seed1', 'phase4_val_seed1', 'candidate_combined',
                 'candidate_objectives', 'appearance_audit'):
        if payloads[name].get('complete') is not True:
            raise ValueError(f'Incomplete required artifact: {name}')

    for name in ('phase0_train', 'phase0_val', 'phase0_candidate',
                 'phase1_matched8', 'phase1_full48',
                 'phase2_train', 'phase2_val', 'phase2_prompt_train', 'phase2_prompt_val',
                 'phase2_input_audit', 'phase2_occlusion_audit', 'gray_replay_audit',
                 'feature_host_audit', 'rgb_targets', 'phase4_train_seed0', 'phase4_val_seed0',
                 'phase4_train_seed1', 'phase4_val_seed1', 'candidate_combined',
                 'candidate_objectives', 'appearance_audit'):
        value = payloads[name]
        if value.get('test_evaluation') is True or value.get('official_test_used') is True:
            raise ValueError(f'Unexpected official-test use in {name}')

    budget = payloads['budget']
    if budget['measured_gpu_job_hours_lower_bound'] > budget['cap_gpu_hours']:
        raise ValueError('Measured GPU time exceeds the authorized cap')
    if len(budget['configuration_interventions']) > budget['configuration_cap']:
        raise ValueError('Configuration count exceeds the authorized cap')
    if payloads['manual_pause'].get('resume_required_user_action') is not True:
        raise ValueError('SkeletonLLM manual hold is missing')
    tests = artifacts['final_mesh_tests'].read_text()
    if '114 passed, 1 skipped' not in tests:
        raise ValueError('Final mesh-focused test log is incomplete')
    return payloads, evidence


def final_report(root: Path, payloads: dict) -> str:
    p0_train, p0_val = payloads['phase0_train'], payloads['phase0_val']
    p2_train, p2_val = payloads['phase2_train'], payloads['phase2_val']
    prompt_train, prompt_val = payloads['phase2_prompt_train'], payloads['phase2_prompt_val']
    p4_train, p4_val = payloads['phase4_train_seed0'], payloads['phase4_val_seed0']
    p4_train1, p4_val1 = payloads['phase4_train_seed1'], payloads['phase4_val_seed1']
    candidate_a, candidate_b = payloads['candidate_combined'], payloads['candidate_objectives']
    colors = payloads['appearance_audit']['conditions']
    budget = payloads['budget']

    lines = [
        '# Mesh Appearance Accuracy Plan: Final Report', '',
        f'Finalized {datetime.now(timezone.utc).astimezone().strftime("%B %d, %Y")}. '
        'Frozen Qwen3.5-9B BF16; all development used the 48 seen NTU actions. '
        'No new v2 official held-out-action test inference was run.', '',
        '## Direct Results', '',
        '| Experiment | Train probe | Validation | Matched validation delta vs Gray |',
        '| --- | ---: | ---: | ---: |',
        f'| Phase 0 static100 | {percent(direct_count(p0_train, "static100"))} | '
        f'{percent(direct_count(p0_val, "static100"))} | -0.42pp |',
        f'| Phase 0 static1000 | {percent(direct_count(p0_train, "static1000"))} | '
        f'{percent(direct_count(p0_val, "static1000"))} | +0.83pp |',
        f'| Phase 2 speed, original prompt | {percent(direct_count(p2_train, "speed"))} | '
        f'{percent(direct_count(p2_val, "speed"))} | +2.50pp |',
        f'| Phase 2 speed, encoding prompt | {percent(direct_count(prompt_train, "speed"))} | '
        f'{percent(direct_count(prompt_val, "speed"))} | +0.42pp |',
        f'| Phase 4 NLL seed0 | {percent(direct_count(p4_train, "nll"))} | '
        f'{percent(direct_count(p4_val, "nll"))} | +1.25pp |',
        f'| Phase 4 RGB feature seed0 | {percent(direct_count(p4_train, "feature"))} | '
        f'{percent(direct_count(p4_val, "feature"))} | +2.08pp |',
        f'| Phase 4 combined seed0 | {percent(direct_count(p4_train, "combined"))} | '
        f'{percent(direct_count(p4_val, "combined"))} | +1.67pp |',
        f'| Phase 4 combined seed1 | {percent(direct_count(p4_train1, "combined"))} | '
        f'{percent(direct_count(p4_val1, "combined"))} | +0.00pp |', '',
        'Absolute Gray accuracy varies modestly between long BF16 processes, so only '
        'same-process paired deltas are interpreted. Combined improves the training probe '
        'in both seeds but fails to reproduce its validation gain.', '',
        '## Candidate Likelihood', '',
        '| Same-process comparison, one validation clip per class | Correct / 48 | Delta vs Gray |',
        '| --- | ---: | ---: |',
        f'| Gray (combined process) | {candidate_count(candidate_a, "gray")[0]}/48 | 0 |',
        f'| Combined seed0 | {candidate_count(candidate_a, "combined_seed0")[0]}/48 | -1 |',
        f'| Combined seed1 | {candidate_count(candidate_a, "combined_seed1")[0]}/48 | -1 |',
        f'| Gray (objective process) | {candidate_count(candidate_b, "gray")[0]}/48 | 0 |',
        f'| NLL seed0 | {candidate_count(candidate_b, "nll")[0]}/48 | '
        f'{candidate_count(candidate_b, "nll")[0]-candidate_count(candidate_b, "gray")[0]:+d} |',
        f'| RGB feature seed0 | {candidate_count(candidate_b, "feature")[0]}/48 | '
        f'{candidate_count(candidate_b, "feature")[0]-candidate_count(candidate_b, "gray")[0]:+d} |', '',
        'No learned objective improves the format-matched candidate ranking. The two Gray '
        'candidate runs also differ slightly across processes, reinforcing the requirement '
        'to use matched controls.', '',
        '## Appearance Magnitude', '',
        '| Condition | Vertex residual RMS | Rendered-pixel residual RMS |',
        '| --- | ---: | ---: |',
    ]
    for name in ('static100', 'static1000', 'nll_seed0', 'feature_seed0',
                 'combined_seed0', 'combined_seed1'):
        value = colors[name]
        lines.append(f'| {name} | {value["gray_residual_rms"]:.5f} | '
                     f'{value["rendered_pixel_residual_rms"]:.5f} |')
    lines += [
        '', 'Feature-only changes colors most strongly, so its instability is not caused by '
        'a no-op renderer or unchanged checkpoint. The learned visual changes simply do not '
        'produce a stable HAR improvement.', '',
        '## Adaptive Decision', '',
        '- Phase 0 established matched Direct baselines and a format-matched candidate evaluator.',
        '- Phase 1 found repeatable but incomplete tiny-set memorization: per-clip tables rose '
        'from 10/16 to 12/16 in two seeds, below the 90% must-overfit target.',
        '- Phase 2 found a one-run speed signal, but it regressed on the training probe and '
        'collapsed from +2.50pp to +0.42pp under the encoding-aware prompt.',
        '- Phase 4 RGB distillation produced seed0 validation signals but the selected combined '
        'objective reproduced as +0.00pp in seed1; candidate ranking also did not improve.',
        '- Phase 3 pose-conditioned training was therefore not launched. The adaptive tree says '
        'to stop the appearance branch when handcrafted encodings and the bounded RGB-feature '
        'attempt do not yield a reproducible benefit. The eight-configuration cap is also full.',
        '- No v2 checkpoint is promoted to the official held-out-action test.', '',
        'The supported conclusion is a negative result for this bounded static/handcrafted '
        'appearance branch, not a proof that all dynamic coloring is impossible. A future project '
        'should prioritize a pose-image/token student or explicitly authorize a new configuration '
        'round for a pose-conditioned network.', '',
        '## Budget And Integrity', '',
        f'- Measured GPU-job lower bound: {budget["measured_gpu_job_hours_lower_bound"]:.2f} '
        f'of {budget["cap_gpu_hours"]} authorized hours.',
        f'- Algorithm interventions: {len(budget["configuration_interventions"])} of '
        f'{budget["configuration_cap"]}.',
        '- Baseline v1 artifacts remained read-only; all v2 outputs use the isolated round1 root.',
        '- SkeletonLLM remains on manual hold and was not automatically resumed.',
        '- Final mesh-focused verification: 114 passed, 1 skipped.',
        '- Full raw summaries, prompts, hashes, checkpoints and commands are linked through '
        '`completion_audit.json` and each immutable contract.', '',
    ]
    return '\n'.join(lines)


def finalize(root: Path, source_plan: Path):
    payloads, evidence = validate_completion(root, source_plan)
    report = final_report(root, payloads)
    (root / 'final_report.md').write_text(report)
    audit = {
        'complete': True,
        'finalized_at': datetime.now(timezone.utc).isoformat(),
        'plan_sha256': file_hash(source_plan),
        'requirements': {
            'phase0_diagnostics': 'complete',
            'phase1_must_overfit_diagnostic': 'complete_below_target',
            'phase2_handcrafted_and_prompt': 'complete_no_reproducible_promotion',
            'renderer_and_input_integrity': 'complete',
            'numerical_gradient_audits': 'complete_with_documented_precision_limitations',
            'phase3_pose_conditioned': 'not_launched_by_adaptive_stop_rule',
            'phase4_objectives_and_rgb_distillation': 'complete_no_reproducible_promotion',
            'candidate_likelihood': 'complete_auxiliary_probe',
            'appearance_statistics_and_examples': 'complete',
            'official_test': 'not_run_no_promoted_candidate',
            'budget': 'within_cap',
            'skeletonllm': 'manual_hold_preserved',
            'tests': '114_passed_1_skipped',
        },
        'decision': 'stop_mesh_appearance_branch_no_official_test_promotion',
        'evidence': evidence,
        'final_report': str(root / 'final_report.md'),
        'final_report_sha256': file_hash(root / 'final_report.md'),
    }
    atomic_json(root / 'completion_audit.json', audit)
    print(json.dumps(audit, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--source-plan', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'docs/mesh_appearance_accuracy_improvement_plan.md')
    args = parser.parse_args()
    finalize(args.root.resolve(), args.source_plan.resolve())


if __name__ == '__main__':
    main()
