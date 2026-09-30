"""Legacy one-hour pilot; respect a later manual SkeletonLLM pause."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from motion_understanding.utils.mesh_experiment import atomic_json

ROOT = Path(__file__).resolve().parents[1]


def resume_training(root, state, env):
    manual_pause = root / 'skeletonllm_manual_pause.json'
    if manual_pause.exists():
        hold = json.loads(manual_pause.read_text())
        if hold.get('resume_required_user_action', True):
            state['resume_state'] = 'suppressed_by_manual_pause'
            return
    pause = json.loads((root / 'skeletonllm_pause.json').read_text())
    query = subprocess.run(['pgrep', '-u', str(os.getuid()), '-f', 'run_ntu_extension_queue.py --section training'],
                           text=True, capture_output=True)
    if query.returncode == 0:
        state['resume_state'] = 'already_running'
        return
    command = pause['resume_command']
    log_path = root / 'logs/skeletonllm_resume.log'
    with log_path.open('a') as log:
        process = subprocess.Popen(command, cwd=pause['resume_cwd'], env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(5)
    if process.poll() is not None:
        raise RuntimeError(f'SkeletonLLM resume failed with exit {process.returncode}')
    state.update(resume_state='queue_started', resumed_queue_pid=process.pid, resumed_at=time.time())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/yzhanghe/ntu_mesh_appearance_v2/round1'))
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    root = args.root
    (root / 'logs').mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(args.gpu), 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
           'PYTHONPATH': str(ROOT / 'src'), 'TOKENIZERS_PARALLELISM': 'false', 'CUDA_HOME': '/usr/local/cuda-12.8',
           'MAX_JOBS': '4', 'PATH': '/data/yzhanghe/venvs/mesh-appearance/bin:/usr/local/cuda-12.8/bin:' + os.environ['PATH']}
    state = {'state': 'running', 'physical_gpu': args.gpu, 'started_at': time.time(),
             'hard_cap_seconds': 3600, 'larger_budget_awaits_confirmation': True}
    journal = root / 'queue_status.json'
    with (root / 'priority_queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + 3600
        atomic_json(journal, state)
        try:
            for stage in ('pilot', 'phase0'):
                remaining = deadline - time.monotonic()
                if remaining < 300:
                    state.update(state='budget_stopped', next_stage=stage)
                    break
                command = [sys.executable, str(ROOT / 'scripts/run_mesh_accuracy.py'), '--root', str(root),
                           '--stage', stage, '--gpu', str(args.gpu), '--wall-minutes', str(remaining / 60)]
                for pid in args.allow_gpu_pid:
                    command.extend(['--allow-gpu-pid', str(pid)])
                state.update(stage=stage, command=command)
                atomic_json(journal, state)
                with (root / 'logs' / f'{stage}.log').open('a') as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        code = process.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=90)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        state.update(state='budget_stopped', next_stage=stage)
                        break
                if code:
                    state.update(state='failed', failed_stage=stage, exit_code=code)
                    break
            else:
                state['state'] = 'complete'
        finally:
            state['finished_at'] = time.time()
            atomic_json(journal, state)
            resume_env = dict(env)
            resume_env.pop('PYTHONPATH', None)
            try:
                resume_training(root, state, resume_env)
            except Exception as exc:
                state.update(resume_state='failed', resume_error=str(exc))
                raise
            finally:
                atomic_json(journal, state)


if __name__ == '__main__':
    main()
