"""Archive the exact current source files named by a mesh trial contract."""
import argparse
import json
from pathlib import Path
import tarfile

from motion_understanding.utils.mesh_experiment import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('contract', type=Path)
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text())
    hashes = contract['signature']['source_sha256']
    repo = Path(__file__).resolve().parents[1]
    output = args.contract.parent/'sources.tar.gz'
    if output.exists():
        raise ValueError('Preserve the existing trial source archive')
    paths = []
    for name, expected in hashes.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or '.tmp' in relative.parts:
            raise ValueError('Unsafe source path in contract')
        path = repo/relative
        if file_hash(path) != expected:
            raise ValueError(f'Source changed since trial launch; cannot archive as original: {name}')
        paths.append((path, name))
    with tarfile.open(output, 'x:gz') as archive:
        for path, name in sorted(paths):
            archive.add(path, arcname=name, recursive=False)
        archive.add(args.contract, arcname='trial_contract.json', recursive=False)
    print(json.dumps({'archive': str(output), 'sha256': file_hash(output), 'source_files': len(paths)}))


if __name__ == '__main__':
    main()
