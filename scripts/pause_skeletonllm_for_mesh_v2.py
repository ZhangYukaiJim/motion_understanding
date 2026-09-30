"""Pause only the explicitly identified owned training job at a complete checkpoint."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

from preempt_for_mesh_demo import checkpoint_ready, owned_process
from motion_understanding.utils.mesh_experiment import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-pid', type=int, required=True)
    parser.add_argument('--launcher-pid', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    if not checkpoint_ready(args.checkpoint):
        raise RuntimeError('Checkpoint is not fully saved; refusing to stop training')
    if not owned_process(args.queue_pid, 'run_ntu_extension_queue.py') or not owned_process(args.launcher_pid, 'torch.distributed.run'):
        raise RuntimeError('Owned queue and launcher must both exist')
    command = Path(f'/proc/{args.launcher_pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    if 'skeletonllm_train_entrypoint.py' not in command:
        raise RuntimeError('Wrong training launcher')
    state = {'state': 'pausing', 'checkpoint': str(args.checkpoint), 'checkpoint_step': int(args.checkpoint.name.split('-')[-1]),
             'queue_pid': args.queue_pid, 'launcher_pid': args.launcher_pid, 'physical_gpu': 1,
             'reason': 'User authorized mesh accuracy plan priority on 2026-09-18',
             'resume_command': ['/home/yzhanghe/motion_understanding/.venv/bin/python',
                                '/home/yzhanghe/motion_understanding/scripts/run_ntu_extension_queue.py', '--section', 'training'],
             'resume_cwd': '/home/yzhanghe/motion_understanding', 'requested_at': time.time()}
    journal = args.output_root / 'skeletonllm_pause.json'
    if journal.exists():
        raise RuntimeError('Pause journal already exists; inspect it before another pause')
    atomic_json(journal, state)
    os.kill(args.launcher_pid, signal.SIGTERM)
    deadline = time.monotonic() + 180
    while owned_process(args.queue_pid, 'run_ntu_extension_queue.py'):
        if time.monotonic() > deadline:
            raise TimeoutError('Queue has not exited; no new GPU job may start')
        time.sleep(2)
    state.update(state='paused', paused_at=time.time())
    atomic_json(journal, state)
    extension_root = args.checkpoint.parents[2]
    atomic_json(extension_root / 'queue_status.json', {'state': 'paused', 'job': 'skeletonllm_2', **state})
    atomic_json(args.checkpoint.parents[1] / 'status.json', {'state': 'paused', 'stage': 'stage2', **state})
    print(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
