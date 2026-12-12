#!/usr/bin/env python3
"""Build an ImageFolder training set (clear/, cloudy/) for train_model.py.

Sources:
  --autolabel DIR   output of autolabel.py: DIR/{night,day}/{Clear,Cloudy}/*.jpg (Hold is skipped)
  --samples DIR...  hand-sorted folders containing Clear/ and Cloudy/ subfolders

Images are shrunk to --max-size px on the long side (training resizes to 224 anyway).
Filenames keep their YYYYMMDD_HHMMSS timestamp so train_model.py can hold out whole days.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


def shrink(job):
    src, dst, size = job
    if dst.exists():
        return 0
    with Image.open(src) as im:
        im = im.convert('RGB')
        im.thumbnail((size, size))
        im.save(dst, quality=90)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--autolabel', type=Path)
    ap.add_argument('--samples', type=Path, nargs='*', default=[])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--max-size', type=int, default=640)
    a = ap.parse_args()

    jobs = []
    def add(folder: Path, cls: str, tag: str):
        for f in sorted(folder.glob('*.jp*g')):
            dst = a.out / cls / f'{tag}_{f.stem}.jpg'
            jobs.append((f, dst, a.max_size))

    if a.autolabel:
        for period in ('night', 'day'):
            for cls in ('Clear', 'Cloudy'):
                add(a.autolabel / period / cls, cls.lower(), f'auto{period}')
    for s in a.samples:
        for cls in ('Clear', 'Cloudy'):
            add(s / cls, cls.lower(), f'hand{s.name}')

    for cls in ('clear', 'cloudy'):
        (a.out / cls).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        made = sum(ex.map(shrink, jobs, chunksize=32))
    counts = {c: len(list((a.out / c).glob('*.jpg'))) for c in ('clear', 'cloudy')}
    print(f'{len(jobs)} images ({made} new) -> {a.out}: {counts}')


if __name__ == '__main__':
    main()
