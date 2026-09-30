"""Freeze train-only probes and provenance without modifying any v1 artifact."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from motion_understanding.models.frozen_qwen_action import action_prompt, MESH_CONTEXT
from motion_understanding.models.qwen_candidate_action import CANDIDATE_FORMAT, CANDIDATE_EVIDENCE
from motion_understanding.utils.mesh_experiment import atomic_json, file_hash, immutable_json, load_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data_preprocessing/scripts'))
from run_ntu_rgbd_demo import build_prompt, CONDITION_CONTEXT  # noqa: E402

TINY_LABELS = ['drink water', 'reading', 'put on jacket', 'hand waving',
               'kicking the air/something', 'phone call', 'bow (bend forward)', 'hug each other']


def balanced_probe(manifest, labels, per_class, seed=0):
    output = []
    for label in labels:
        group = [row for row in manifest['clips'] if row['action'] == label]
        group.sort(key=lambda row: hashlib.sha256(f'{seed}:{row["id"]}'.encode()).hexdigest())
        if len(group) < per_class:
            raise ValueError(f'Not enough training clips for {label}')
        output.extend(group[:per_class])
    return {'action_labels': labels, 'clips': output, 'seed': seed, 'selection': 'sha256(seed:id) per class',
            'diagnostic_training_only': True, 'total_clips': len(output)}


def code_provenance():
    files = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=ROOT).decode().split('\0')
    paths = sorted({p for p in files if p and p.split('/')[0] in ('src', 'scripts', 'configs', 'tests', 'docs', 'data_preprocessing')
                    and Path(p).suffix in ('.py', '.yaml', '.yml', '.md', '.html') and (ROOT / p).is_file()})
    return {'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'git_branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip(),
            'git_status': subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=ROOT, text=True),
            'source_sha256': {p: file_hash(ROOT / p) for p in paths}, 'worktree': str(ROOT)}


def direct_prompt(labels):
    return build_prompt(condition='mesh_only', action_labels=labels, fewshot=False, cot=False).replace(CONDITION_CONTEXT['mesh_only'], MESH_CONTEXT)


def prepare(base_path, output):
    base = load_config(base_path)
    source = Path(base['output_root'])
    output = output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('v2 output must be separate from v1')
    train_path, val_path = source / 'manifests/train.json', source / 'manifests/val.json'
    train, val = json.loads(train_path.read_text()), json.loads(val_path.read_text())
    def ids(manifest):
        return {row['id'] for row in manifest['clips']}
    if ids(train) & ids(val) or set(train['action_labels']) != set(val['action_labels']):
        raise ValueError('Invalid train/validation split')
    probe = balanced_probe(train, train['action_labels'], 2)
    tiny = balanced_probe(train, TINY_LABELS, 2)
    candidate = balanced_probe(train, TINY_LABELS[:2], 1)
    candidate['action_labels'] = train['action_labels']
    pilot = {'action_labels': train['action_labels'], 'clips': probe['clips'][:20],
             'diagnostic_training_only': True, 'total_clips': 20}
    for name, manifest in [('train_probe', probe), ('val', val), ('tiny', tiny), ('candidate_probe', candidate), ('pilot20', pilot)]:
        manifest = {**manifest, 'parent_manifest_sha256': file_hash(val_path if name == 'val' else train_path),
                    'split': 'val' if name == 'val' else 'train', 'official_test_used': False}
        immutable_json(output / 'manifests' / f'{name}.json', manifest)
    config = {'version': 2, 'output_root': str(output), 'baseline_root': str(source), 'seed': 0,
              'model': base['model'], 'render': base['render'], 'appearance': base['appearance'],
              'training': {'learning_rate': .001, 'max_steps': 200, 'accumulation': 4, 'evaluate_every': 25,
                           'smoothness_weight': 0.0, 'gray_weight': 0.0, 'seeds': [0, 1], 'grid_bins': 4},
              'selected_checkpoint': str(next((source / 'runs/pilot/best').glob('*.ckpt'))),
              'final_checkpoint': str(source / 'runs/pilot/final.ckpt'),
              'evaluation': {'max_new_tokens': 192, 'primary': 'free_generation_strict_label',
                  'auxiliary': 'mean_candidate_log_likelihood_including_eos', 'candidate_batch_size': 1},
              'budget': {'max_configurations_proposed': 8, 'gpu_hours_proposed': 24, 'full_round_authorized': False},
              'official_test_previously_inspected': True, 'test_evaluation_enabled': False}
    immutable_json(output / 'config.json', config)
    immutable_json(output / 'prompts.json', {'direct48': direct_prompt(train['action_labels']),
                   'tiny_direct8': direct_prompt(TINY_LABELS), 'tiny_training8': action_prompt(TINY_LABELS),
                   'candidate_answer_format': CANDIDATE_FORMAT,
                   'candidate_answer_template':
                       '{"label":"<candidate>","evidence":"' + CANDIDATE_EVIDENCE + '"} + EOS'})
    immutable_json(output / 'baseline_contract.json', {'source': str(source), 'train_sha256': file_hash(train_path),
        'val_sha256': file_hash(val_path), 'topology_sha256': file_hash(source / 'topology.npz'),
        'raster_contract_sha256': file_hash(source / 'raster_contract.json'),
        'checkpoint_sha256': {key: file_hash(Path(config[key])) for key in ('selected_checkpoint', 'final_checkpoint')},
        'baseline_config_sha256': file_hash(base_path)})
    plan = ROOT / 'docs/mesh_appearance_accuracy_improvement_plan.md'
    destination = output / 'plan.md'
    if destination.exists() and file_hash(destination) != file_hash(plan):
        raise ValueError('Execution plan changed; create a new experiment root')
    if not destination.exists():
        shutil.copyfile(plan, destination)
    if not (output / 'preparation_provenance.json').exists():
        atomic_json(output / 'preparation_provenance.json', code_provenance())
    print(json.dumps({'output_root': str(output), 'train_probe': 96, 'validation': 240,
                      'tiny': 16, 'tiny_classes': TINY_LABELS, 'test_evaluation_enabled': False}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--output-root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    args = parser.parse_args()
    prepare(args.baseline_config, args.output_root)
