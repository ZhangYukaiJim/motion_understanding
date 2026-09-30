"""Preempt our SkeletonLLM queue at a complete checkpoint, then resume it."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from motion_understanding.utils.mesh_experiment import atomic_json, load_config

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = Path('/data/yzhanghe/ntu_rgbd_60_extensions_20260910')


def owned_process(pid, marker):
    path = Path(f'/proc/{pid}')
    if not path.exists():
        return False
    if path.stat().st_uid != os.getuid():
        raise PermissionError(f'PID {pid} is not owned by this user')
    if (path / 'stat').read_text().split(') ', 1)[1].startswith('Z'):
        return False
    command = (path / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
    if not command:
        return False
    if marker not in command:
        raise ValueError(f'PID {pid} does not match the expected workload')
    return True


def checkpoint_ready(path, min_age=10):
    try:
        step = int(path.name.removeprefix('checkpoint-'))
        state = json.loads((path / 'trainer_state.json').read_text())
        index = json.loads((path / 'model.safetensors.index.json').read_text())
        latest = (path / 'latest').read_text().strip()
        if state['global_step'] != step or latest != f'global_step{step}':
            return False
        files = [path / 'trainer_state.json', path / 'rng_state.pth',
                 path / latest / 'mp_rank_00_model_states.pt',
                 path / latest / 'bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt']
        files.extend(path / shard for shard in set(index['weight_map'].values()))
        return all(file.stat().st_size > 0 and time.time() - file.stat().st_mtime >= min_age for file in files)
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return False


def run(args):
    config = load_config(args.config)
    workload = getattr(args, 'workload', 'demo')
    reason = 'mesh appearance full Direct evaluation priority' if workload == 'full-direct' else 'mesh appearance demo priority'
    root = Path(config['output_root'])
    journal = root / 'priority_handoff.json'
    stage = EXTENSION_ROOT / 'skeletonllm/stage2'
    checkpoint = stage / f'checkpoint-{args.checkpoint_step}'
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '1', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
           'TOKENIZERS_PARALLELISM': 'false', 'CUDA_HOME': '/usr/local/cuda-12.8', 'MAX_JOBS': '4',
           'PATH': '/data/yzhanghe/venvs/mesh-appearance/bin:/usr/local/cuda-12.8/bin:' + os.environ['PATH']}
    resume = [str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/run_ntu_extension_queue.py'), '--section', 'training']
    state = {'state': 'waiting_checkpoint', 'workload': workload, 'checkpoint': str(checkpoint), 'physical_gpu': 1,
             'queue_pid': args.queue_pid, 'launcher_pid': args.launcher_pid, 'resume_command': resume,
             'allowed_external_gpu_pids': args.allow_gpu_pid, 'requested_at': time.time()}
    with (root / 'priority_handoff.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if journal.exists():
            atomic_json(root / 'handoffs' / f'before_{workload}_{time.time_ns()}.json', json.loads(journal.read_text()))
        atomic_json(journal, state)
        while not checkpoint_ready(checkpoint):
            if not owned_process(args.launcher_pid, 'torch.distributed.run'):
                raise RuntimeError('Training launcher exited before the requested checkpoint was complete')
            atomic_json(root / 'pipeline_status.json', {'state': 'waiting_checkpoint', 'stage': f'skeletonllm_step_{args.checkpoint_step}', 'physical_gpu': 1, 'next_workload': workload})
            print(f'Waiting for complete {checkpoint.name}', flush=True)
            time.sleep(10)
        if not owned_process(args.launcher_pid, 'torch.distributed.run'):
            raise RuntimeError('Training launcher disappeared before preemption')
        state.update(state='preempting', paused_at=time.time())
        atomic_json(journal, state)
        try:
            os.kill(args.launcher_pid, signal.SIGTERM)
            deadline = time.monotonic() + 180
            while owned_process(args.queue_pid, 'run_ntu_extension_queue.py'):
                if time.monotonic() > deadline:
                    raise TimeoutError('Original training queue has not exited; no second GPU job launched')
                time.sleep(2)
            state['state'] = 'mesh_full_direct' if workload == 'full-direct' else 'mesh_demo'
            atomic_json(journal, state)
            atomic_json(EXTENSION_ROOT / 'queue_status.json', {'state': 'paused', 'job': 'skeletonllm_2',
                        'reason': reason, 'checkpoint': str(checkpoint), 'updated_at': time.time()})
            atomic_json(EXTENSION_ROOT / 'skeletonllm/status.json', {'state': 'paused', 'stage': 'stage2',
                        'checkpoint': str(checkpoint), 'reason': reason})
            script = 'run_mesh_appearance_full_direct.py' if workload == 'full-direct' else 'run_mesh_appearance_demo.py'
            command = [config['python'], str(ROOT / 'scripts' / script), '--config', str(args.config.resolve()), '--gpu', '1']
            if workload == 'demo':
                command.extend(['--per-class', str(args.per_class)])
            for pid in args.allow_gpu_pid:
                command.extend(['--allow-gpu-pid', str(pid)])
            log_name = 'full_direct_gpu1.log' if workload == 'full-direct' else 'demo_gpu1.log'
            with (root / 'logs' / log_name).open('a') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            state['demo_exit_code'] = result.returncode
            state['evaluation_exit_code'] = result.returncode
            if result.returncode:
                raise RuntimeError(f'Mesh demo exited {result.returncode}; original training will still resume')
        finally:
            if not owned_process(args.queue_pid, 'run_ntu_extension_queue.py'):
                state['state'] = 'resuming_original_queue'
                atomic_json(journal, state)
                resume_log = EXTENSION_ROOT / 'logs' / f'queue-after-mesh-{workload}-{time.strftime("%Y%m%d")}.log'
                with resume_log.open('a') as log:
                    process = subprocess.Popen(resume, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                time.sleep(5)
                if process.poll() is not None:
                    state.update(state='resume_failed', resume_exit_code=process.returncode)
                    atomic_json(journal, state)
                    raise RuntimeError('Original queue restart failed; inspect its resume log')
                state.update(state='original_queue_resumed', resumed_at=time.time(), resumed_queue_pid=process.pid)
                atomic_json(journal, state)
                print(f'Original training queue resumed, PID {process.pid}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment/ntu_mesh_static_qwen35.yaml')
    parser.add_argument('--queue-pid', type=int, required=True)
    parser.add_argument('--launcher-pid', type=int, required=True)
    parser.add_argument('--checkpoint-step', type=int, required=True)
    parser.add_argument('--per-class', type=int, default=5)
    parser.add_argument('--workload', choices=['demo', 'full-direct'], default='demo')
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    run(parser.parse_args())
