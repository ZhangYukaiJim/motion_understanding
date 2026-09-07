from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/continue_ntu_full_benchmark.sh"


@pytest.mark.parametrize("fail_mesh", [False, True])
def test_pipeline_prioritizes_mesh_before_draction(tmp_path: Path, fail_mesh: bool) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    output = tmp_path / "output"
    events = tmp_path / "events.jsonl"
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        f"#!{sys.executable}\n"
        """
import json
import os
from pathlib import Path
import sys
import time

args = sys.argv[1:]
output = Path(os.environ['OUTPUT_ROOT'])
if 'http.server' in args:
    status = output / 'logs/pipeline.status'
    while True:
        text = status.read_text() if status.exists() else ''
        if text.startswith('complete:') or '_failed' in text:
            sys.exit(0)
        time.sleep(0.01)

stage = args[args.index('--stage') + 1]
condition = args[args.index('--condition') + 1] if '--condition' in args else None
event = {
    'stage': stage, 'condition': condition, 'partial': '--allow-partial' in args,
    'cuda': os.environ.get('CUDA_VISIBLE_DEVICES'),
    'egl': os.environ.get('EGL_DEVICE_ID'),
}
with open(os.environ['EVENTS'], 'a') as handle:
    handle.write(json.dumps(event) + '\\n')
if stage == 'merge-prepare':
    (output / 'manifest.json').write_text(json.dumps({'conditions': ['mesh_only', 'draction']}))
elif stage == 'infer':
    if condition == 'mesh_only' and os.environ['FAIL_MESH'] == '1':
        sys.exit(7)
    if condition == 'draction':
        assert (output / 'mesh_only.done').exists()
    (output / (condition + '.done')).touch()
elif stage == 'report':
    if '--allow-partial' not in args:
        assert all((output / (c + '.done')).exists() for c in ('mesh_only', 'draction'))
    (output / 'benchmark').mkdir(exist_ok=True)
    (output / 'benchmark/summary.json').write_text('{}')
"""
    )
    fake_uv.chmod(0o755)
    for name, body in {
        "curl": "import json\nprint(json.dumps({'done': True}))\n",
        "sleep": "import time\ntime.sleep(0.03)\n",
    }.items():
        executable = bin_dir / name
        executable.write_text(f"#!{sys.executable}\n{body}")
        executable.chmod(0o755)

    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "OUTPUT_ROOT": str(output),
        "RUN_DIR": str(output / "logs/test"),
        "PREPARE_SHARDS": "2",
        "EVENTS": str(events),
        "FAIL_MESH": "1" if fail_mesh else "0",
        "CUDA_VISIBLE_DEVICES": "0",
        "EGL_DEVICE_ID": "0",
    }
    process = subprocess.Popen(
        ["bash", str(SCRIPT)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        process.communicate()
        raise

    assert process.returncode == (1 if fail_mesh else 0), stdout + stderr
    calls = [json.loads(line) for line in events.read_text().splitlines()]
    assert all(call['cuda'] == '1' and call['egl'] == '1' for call in calls)
    preparations = [call for call in calls if call['stage'] == 'prepare']
    assert len(preparations) == 2
    assert all(call['condition'] is None for call in preparations)
    assert sum(call['stage'] == 'merge-prepare' for call in calls) == 1
    inference = [call['condition'] for call in calls if call['stage'] == 'infer']
    assert inference == (['mesh_only'] if fail_mesh else ['mesh_only', 'draction'])
    reports = [call for call in calls if call['stage'] == 'report']
    assert all(call['partial'] for call in reports[:-1])
    assert reports[-1]['partial'] is fail_mesh
    if not fail_mesh:
        assert (output / 'logs/test/mesh_only/completed-benchmark/summary.json').is_file()
        assert (output / 'logs/test/draction/completed-benchmark/summary.json').is_file()
