"""Take over a priority queue's remaining budget without interrupting its worker."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from motion_understanding.utils.mesh_experiment import atomic_json
from mesh_accuracy_priority_queue import resume_training

ROOT = Path(__file__).resolve().parents[1]


def process_info(pid):
    path = Path(f'/proc/{pid}')
    try:
        if path.stat().st_uid != os.getuid():
            raise RuntimeError(f'Process {pid} belongs to another user')
        fields = (path / 'stat').read_text().rsplit(') ', 1)[1].split()
        args = (path / 'cmdline').read_bytes().decode().split('\0')
        return {'state': fields[0], 'ppid': int(fields[1]), 'start': fields[19], 'args': args}
    except FileNotFoundError:
        return None


def validate_processes(supervisor, worker):
    if not supervisor or not worker or supervisor['state'] in ('Z', 'T') or worker['state'] == 'Z':
        raise RuntimeError('Expected a live, running priority queue and Phase 0 worker')
    if not any(Path(arg).name == 'mesh_accuracy_priority_queue.py' for arg in supervisor['args']):
        raise RuntimeError('Unexpected supervisor command')
    if not any(Path(arg).name == 'run_mesh_accuracy.py' for arg in worker['args']):
        raise RuntimeError('Unexpected worker command')
    if '--stage' not in worker['args'] or worker['args'][worker['args'].index('--stage') + 1] != 'phase0':
        raise RuntimeError('Only a Phase 0 worker can be followed by this audit')


def interrupted(signum, frame):
    raise InterruptedError(f'Audit handoff interrupted by signal {signum}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--queue-pid', type=int, required=True)
    parser.add_argument('--worker-pid', type=int, required=True)
    parser.add_argument('--allow-gpu-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    supervisor, worker = process_info(args.queue_pid), process_info(args.worker_pid)
    validate_processes(supervisor, worker)
    if worker['ppid'] != args.queue_pid:
        raise RuntimeError('Worker is not a child of the selected queue')
    queue = json.loads((args.root / 'queue_status.json').read_text())
    if queue['state'] != 'running' or queue['stage'] != 'phase0':
        raise RuntimeError('Queue is no longer running Phase 0')
    deadline = queue['started_at'] + queue['hard_cap_seconds']
    if deadline - time.time() < 180:
        raise RuntimeError('Insufficient original budget for an audit')
    journal = args.root / 'audits/gradient_handoff_takeover.json'
    state = {'state': 'waiting_for_phase0', 'queue_pid': args.queue_pid, 'worker_pid': args.worker_pid,
             'original_deadline': deadline, 'started_at': time.time(), 'budget_extended': False}
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupted)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(queue['physical_gpu']),
           'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'PYTHONPATH': str(ROOT / 'src')}
    adopted = False
    try:
        # The worker was launched in its own session, so terminating only its
        # scheduler leaves evaluation running and transfers the resume duty here.
        os.kill(args.queue_pid, signal.SIGTERM)
        adopted = True
        for _ in range(50):
            current = process_info(args.queue_pid)
            if not current or current['state'] == 'Z':
                break
            time.sleep(.1)
        else:
            raise RuntimeError('Original scheduler did not terminate')
        atomic_json(journal, state)
        while time.time() < deadline - 120:
            current = process_info(args.worker_pid)
            if not current or current['state'] == 'Z':
                break
            if current['start'] != worker['start']:
                raise RuntimeError('Worker PID was reused')
            time.sleep(2)
        else:
            state['state'] = 'audit_skipped_insufficient_budget'
            return
        status = json.loads((args.root / 'status.json').read_text())
        if status['state'] != 'complete' or status['stage'] != 'phase0':
            raise RuntimeError('Phase 0 did not complete successfully; do not start another GPU job')
        command = [sys.executable, str(ROOT / 'scripts/audit_mesh_gradient_modes.py'),
                   '--root', str(args.root), '--gpu', str(queue['physical_gpu'])]
        for pid in args.allow_gpu_pid:
            command.extend(['--allow-gpu-pid', str(pid)])
        state.update(state='auditing', command=command, phase0_completed_at=time.time())
        atomic_json(journal, state)
        with (args.root / 'logs/gradient_modes_v2.log').open('a') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=min(600, deadline - time.time() - 30))
        state.update(state='complete' if result.returncode == 0 else 'audit_failed', exit_code=result.returncode)
    except BaseException as exc:
        state.update(state='failed', error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        if adopted:
            # Never resume another GPU job while the adopted worker is alive.
            current = process_info(args.worker_pid)
            if current and current['state'] != 'Z' and current['start'] == worker['start']:
                os.kill(args.worker_pid, signal.SIGTERM)
                for _ in range(90):
                    current = process_info(args.worker_pid)
                    if not current or current['state'] == 'Z':
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError('Worker still alive; refusing concurrent SkeletonLLM resume')
            resume_env = dict(env)
            resume_env.pop('PYTHONPATH', None)
            resume_training(args.root, state, resume_env)
            queue.update(state=state['state'], finished_at=time.time(),
                         resume_state=state.get('resume_state'), resumed_queue_pid=state.get('resumed_queue_pid'),
                         audit_handoff=str(journal))
            atomic_json(args.root / 'queue_status.json', queue)
        state['finished_at'] = time.time()
        atomic_json(journal, state)


if __name__ == '__main__':
    main()
