"""Check the distributed repository files against CHECKSUMS.sha256."""
from pathlib import Path
import argparse
import hashlib
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = root / 'CHECKSUMS.sha256'
    failed = []
    count = 0
    for line in manifest.read_text().splitlines():
        expected, relative = line.split('  ', 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Checksum path leaves repository')
        count += 1
        if not path.is_file():
            failed.append(relative + ': missing')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failed.append(relative + ': changed')
    if failed:
        print('\n'.join(failed), file=sys.stderr)
        return 1
    print(f'PASS: {count} distributed files match CHECKSUMS.sha256.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
