"""Pause the owned SkeletonLLM queue without scheduling an automatic resume."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import time

from motion_understanding.utils.mesh_experiment import atomic_json
from preempt_for_mesh_demo import checkpoint_ready, owned_process


EXTENSION_ROOT = Path('/data/yzhanghe/ntu_rgbd_60_extensions_20260910')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-pid', type=int, required=True)
    parser.add_argument('--launcher-pid', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    if not checkpoint_ready(args.checkpoint):
        raise RuntimeError('Checkpoint is not complete and stable; refusing to stop training')
    if not owned_process(args.queue_pid, 'run_ntu_extension_queue.py'):
        raise RuntimeError('Queue PID is not the owned SkeletonLLM queue')
    if not owned_process(args.launcher_pid, 'torch.distributed.run'):
        raise RuntimeError('Launcher PID is not the owned torch.distributed launcher')
    command = Path(f'/proc/{args.launcher_pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    if 'skeletonllm_train_entrypoint.py' not in command:
        raise RuntimeError('Launcher is not running SkeletonLLM training')
    journal = args.output_root / 'skeletonllm_manual_pause.json'
    if journal.exists():
        raise RuntimeError(f'Pause journal already exists: {journal}')
    state = {
        'state': 'pausing',
        'checkpoint': str(args.checkpoint),
        'checkpoint_step': int(args.checkpoint.name.split('-')[-1]),
        'queue_pid': args.queue_pid,
        'launcher_pid': args.launcher_pid,
        'physical_gpu': 1,
        'reason': 'User requested mesh appearance plan priority; no automatic resume',
        'resume_required_user_action': True,
        'requested_at': time.time(),
    }
    atomic_json(journal, state)
    os.kill(args.launcher_pid, signal.SIGTERM)
    deadline = time.monotonic() + 180
    while owned_process(args.queue_pid, 'run_ntu_extension_queue.py'):
        if time.monotonic() > deadline:
            raise TimeoutError('SkeletonLLM queue did not exit within 180 seconds')
        time.sleep(2)
    state.update(state='paused', paused_at=time.time())
    atomic_json(journal, state)
    atomic_json(EXTENSION_ROOT / 'queue_status.json', {'state': 'paused', 'job': 'skeletonllm_2', **state})
    atomic_json(EXTENSION_ROOT / 'skeletonllm/status.json', {'state': 'paused', 'stage': 'stage2', **state})
    print(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
