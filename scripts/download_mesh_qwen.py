"""Download a pinned public Qwen checkpoint with resumable curl and LFS checksums."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def download(destination, revision):
    base = 'https://huggingface.co'
    repo = 'Qwen/Qwen3.5-9B'
    metadata = json.loads(subprocess.check_output([
        'curl', '-sSfL', '--retry', '5', '--retry-all-errors',
        f'{base}/api/models/{repo}/tree/{revision}',
    ]))
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for entry in metadata:
        if entry['type'] != 'file' or entry['path'].startswith('.'):
            continue
        name = entry['path']
        if Path(name).name != name:
            raise ValueError(f'Unexpected model path: {name}')
        path = destination / name
        expected = entry.get('lfs', {}).get('oid')
        if not (path.exists() and path.stat().st_size == entry['size']
                and (not expected or sha256(path) == expected)):
            partial = path.with_name(path.name + '.partial')
            subprocess.run([
                'curl', '-fL', '--retry', '8', '--retry-all-errors',
                '--connect-timeout', '30', '--speed-time', '120', '--speed-limit', '1024',
                '--continue-at', '-', '--output', str(partial),
                f'{base}/{repo}/resolve/{revision}/{name}',
            ], check=True)
            if partial.stat().st_size != entry['size']:
                raise ValueError(f'Wrong file size: {name}')
            if expected and sha256(partial) != expected:
                raise ValueError(f'Wrong LFS checksum: {name}')
            partial.replace(path)
        records.append({'path': name, 'size': path.stat().st_size, 'sha256': sha256(path)})
        print(f'Verified {name}', flush=True)
    manifest = destination / 'download_manifest.json'
    manifest.write_text(json.dumps({'repo': repo, 'revision': revision, 'files': records}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=Path('/data/yzhanghe/models/Qwen3.5-9B'))
    parser.add_argument('--revision', default='c202236235762e1c871ad0ccb60c8ee5ba337b9a')
    args = parser.parse_args()
    download(args.destination, args.revision)
