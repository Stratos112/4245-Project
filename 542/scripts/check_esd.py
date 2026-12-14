#!/usr/bin/env python3
"""Check the ESD wav files: which ones can't be opened, and do they match a known-good copy?

On the machine where the files work (writes data/esd_crc32.csv, ~1 minute):
    python check_esd.py --make-checksums

Copy that csv next to the data on the failing machine, then there:
    python check_esd.py                       # all speakers
    python check_esd.py --speakers 0014       # just one

Read-only: it never modifies or deletes anything.
"""
import argparse
import csv
import platform
import sys
import zlib
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / 'data' / 'Emotion Speech Dataset'
DEFAULT_SUMS = HERE / 'data' / 'esd_crc32.csv'


def crc32(path):
    crc = 0
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 20):
            crc = zlib.crc32(chunk, crc)
    return crc


def speaker_dirs(root, wanted):
    return [d for d in sorted(root.iterdir()) if d.is_dir() and (not wanted or d.name in wanted)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--checksums', type=Path, default=DEFAULT_SUMS)
    ap.add_argument('--make-checksums', action='store_true')
    ap.add_argument('--speakers', nargs='*', default=[])
    ap.add_argument('--show', type=int, default=8, help='how many failing files to print in detail per speaker')
    args = ap.parse_args()

    if args.make_checksums:
        rows = []
        for d in speaker_dirs(args.root, args.speakers):
            for p in sorted(d.glob('*/*.wav')):
                if not p.name.startswith('._'):
                    rows.append((p.relative_to(args.root).as_posix(), p.stat().st_size, crc32(p)))
            print(d.name, 'done', flush=True)
        args.checksums.parent.mkdir(parents=True, exist_ok=True)
        with open(args.checksums, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['path', 'size', 'crc32']); w.writerows(rows)
        print(f'wrote {len(rows)} rows to {args.checksums}')
        return

    print('python', sys.version.split()[0], '|', platform.platform(), platform.machine())
    print('soundfile', sf.__version__, '| libsndfile', sf.__libsndfile_version__)
    known = {}
    if args.checksums.exists():
        with open(args.checksums, newline='') as f:
            known = {r['path']: (int(r['size']), int(r['crc32'])) for r in csv.DictReader(f)}
        print(f'comparing against {len(known)} known-good files from {args.checksums}')
    else:
        print('no checksum file found: only checking whether each file opens (see --make-checksums)')

    problems = 0
    for d in speaker_dirs(args.root, args.speakers):
        wavs = sorted(p for p in d.glob('*/*.wav') if not p.name.startswith('._'))
        junk = [p for p in d.rglob('*') if p.is_file() and (p.name.startswith('._') or p.name == '.DS_Store')]
        unreadable, wrong_size, wrong_crc = [], [], []
        for p in wavs:
            rel = p.relative_to(args.root).as_posix()
            try:
                sf.info(p)
            except Exception as e:                      # keep going: we want the full list, not just the first failure
                with open(p, 'rb') as f:
                    unreadable.append((rel, p.stat().st_size, f.read(48).hex(), str(e).strip()))
            if rel in known:
                size, crc = known[rel]
                if p.stat().st_size != size:
                    wrong_size.append((rel, p.stat().st_size, size))
                elif crc32(p) != crc:
                    wrong_crc.append(rel)
        expected = {k for k in known if k.startswith(d.name + '/')}
        missing = sorted(expected - {p.relative_to(args.root).as_posix() for p in wavs})
        print(f'\n{d.name}: {len(wavs)} wavs | unreadable {len(unreadable)} | wrong size {len(wrong_size)} | '
              f'same size but different bytes {len(wrong_crc)} | missing {len(missing)} | stray ._/.DS_Store files {len(junk)}')
        problems += len(unreadable) + len(wrong_size) + len(wrong_crc) + len(missing)
        for rel, size, head, err in unreadable[:args.show]:
            print(f'   cannot open {rel} ({size} bytes)\n      error: {err}\n      first 48 bytes: {head}')
        for rel, got, want in wrong_size[:args.show]:
            print(f'   size differs {rel}: {got} here vs {want} known-good' + (' (truncated)' if got < want else ''))
        for rel in wrong_crc[:args.show]:
            print(f'   content differs {rel}')
        for rel in missing[:args.show]:
            print(f'   missing {rel}')
    if problems:
        sys.exit(f'\n{problems} problem file(s) found')
    print('\nall files OK')


if __name__ == '__main__':
    main()
