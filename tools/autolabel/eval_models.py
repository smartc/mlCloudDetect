#!/usr/bin/env python3
"""Compare ONNX cloud models on ImageFolder sets, with detector.py's preprocessing.

usage: eval_models.py --models a.onnx b.onnx --sets name=DIR ... [--heldout DATASET_DIR]

--heldout rebuilds train_model.py's grouped validation split for DATASET_DIR and scores
only those images (the days the new model never trained on).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def preprocess(path, size=224):
    im = Image.open(path).convert('RGB').resize((size, size))
    a = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return a


def heldout_files(dataset):
    from torchvision import datasets
    from sklearn.model_selection import StratifiedGroupKFold
    from train_model import _capture_group
    ds = datasets.ImageFolder(dataset)
    targets = [t for _, t in ds.samples]
    groups = [_capture_group(p) for p, _ in ds.samples]
    _, val = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(range(len(targets)), targets, groups))
    return [(ds.samples[i][0], ds.classes[ds.samples[i][1]]) for i in val]


def folder_files(d):
    return [(str(p), c.name) for c in sorted(Path(d).iterdir()) if c.is_dir() for p in sorted(c.glob('*.jp*g'))]


def run(model, files, batch=64):
    sess = ort.InferenceSession(model, providers=ort.get_available_providers())
    inp = sess.get_inputs()[0]
    nchw = inp.shape[1] == 3
    probs = []
    for i in range(0, len(files), batch):
        x = np.stack([preprocess(f) for f, _ in files[i:i + batch]])
        if nchw:
            x = x.transpose(0, 3, 1, 2)
        if isinstance(inp.shape[0], int) and inp.shape[0] == 1:
            out = np.concatenate([sess.run(None, {inp.name: x[j:j + 1]})[0] for j in range(len(x))])
        else:
            out = sess.run(None, {inp.name: x})[0]
        probs += list(out[:, 0])
    return probs


def report(name, files, preds):
    c = Counter((t, p) for (_, t), p in zip(files, preds))
    tp_clear = c[('clear', 'clear')]; fn_clear = c[('clear', 'cloudy')]
    fp_clear = c[('cloudy', 'clear')]; tn = c[('cloudy', 'cloudy')]
    n = len(files)
    acc = (tp_clear + tn) / n * 100
    prec = tp_clear / max(1, tp_clear + fp_clear) * 100
    rec = tp_clear / max(1, tp_clear + fn_clear) * 100
    print(f'  {name:28} acc {acc:5.1f}%  | clear->clear {tp_clear:4} clear->cloudy {fn_clear:4} | '
          f'cloudy->clear {fp_clear:4} cloudy->cloudy {tn:4} | Clear precision {prec:5.1f}% recall {rec:5.1f}%')
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--sets', nargs='*', default=[])
    ap.add_argument('--heldout')
    ap.add_argument('--thresholds', type=float, nargs='+', default=[0.5],
                    help='call Clear when P(clear) >= threshold (0.5 = argmax)')
    a = ap.parse_args()
    sets = [(s.split('=', 1)[0], folder_files(s.split('=', 1)[1])) for s in a.sets]
    if a.heldout:
        sets.insert(0, ('held-out days', heldout_files(a.heldout)))
    for sname, files in sets:
        print(f'{sname}: {len(files)} images {dict(Counter(t for _, t in files))}')
        for m in a.models:
            probs = run(m, files)
            for th in a.thresholds:
                preds = ['clear' if p >= th else 'cloudy' for p in probs]
                report(f'{Path(m).name} P(clear)>={th}', files, preds)
                if sname.startswith('hand'):  # break down by the original CloudRoll label
                    by = Counter((Path(f).name.split('_')[0], p) for (f, _), p in zip(files, preds))
                    print('      by label:', {lab: f"{by[(lab, 'clear')]} clear / {by[(lab, 'cloudy')]} cloudy"
                                              for lab in ('clear', 'thin', 'partly', 'overcast')})


if __name__ == '__main__':
    main()
