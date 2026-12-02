"""End-to-end wiring check with the real pretrained proposed model on SYNTHETIC noise images.

It trains for a few epochs, validates, tests, then verifies that reloading the locked checkpoint reproduces the
validation predictions byte for byte. The images carry no signal, so the metrics mean nothing. Only the plumbing
(download, fine-tuning, checkpoint save/lock/reload, evaluation export) is being tested.

    python smoke_pretrained.py [--epochs 2] [--device cpu]
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import run
from protocol import assign, index, write_rows
from study import CLASSES, CONDITIONS


def make_dataset(root, per_class):
    rng = np.random.default_rng(0)
    for label in CLASSES:
        for i in range(per_class):
            path = root / 'images' / 'synthetic' / label / f'{i}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(path)
    rows = assign(index(root / 'images'), 3)
    for r in rows:
        r['box'] = '4 4 60 44'
    write_rows(root / 'split.csv', rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    p.add_argument('--per-class', type=int, default=10)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        make_dataset(root, a.per_class)
        common = ['--manifest', str(root / 'split.csv'), '--root', str(root / 'images'),
                  '--run', str(root / 'run'), '--device', a.device]
        steps = [('train', ['--model', 'proposed', '--epochs', str(a.epochs), '--batch', '4',
                            '--condition', CONDITIONS[-1]]), ('validate', []), ('test', [])]
        for action, extra in steps:
            with mock.patch.object(sys, 'argv', ['run.py', action, *common, *extra]):
                run.main()
            print('ok', action, flush=True)
        folder = root / 'run'
        same = ((folder / 'validation' / 'predictions.csv').read_bytes()
                == (folder / 'validate' / 'predictions.csv').read_bytes())
        lock = json.loads((folder / 'complete.json').read_text())
        print(json.dumps(dict(reload_reproduces_validation_predictions=same, best_epoch=lock['epoch'],
                              checkpoint_mb=round((folder / 'best.safetensors').stat().st_size / 1e6, 1),
                              note='synthetic noise images: metrics are meaningless'), indent=2))
        return 0 if same else 1


if __name__ == '__main__':
    sys.exit(main())
