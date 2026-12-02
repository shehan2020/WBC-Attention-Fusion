"""In-process tests for run.py: checkpoint selection, locking, reproducibility and split isolation.

Software tests on synthetic images and the tiny smoke model; they say nothing about scientific performance.
"""
import argparse
import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image
from torch import nn

import run
from protocol import CLASSES, assign, digest, index, load, weights, write_rows
from study import CONDITIONS

SOURCE = 'raabin' if len(CLASSES) == 5 else 'demo'


def make_dataset(root, per_class=12):
    for k, label in enumerate(CLASSES):
        for i in range(per_class):
            f = root / 'images' / SOURCE / label / f'{i}.png'
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (16, 20), (i * 7 % 255, k * 40, 60)).save(f)
    rows = assign(index(root / 'images'), 3)
    for r in rows:
        r['box'] = '1 1 14 17'
    write_rows(root / 'split.csv', rows)
    return rows


class RunTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = make_dataset(self.root)

    def main(self, action, run_dir='run', *extra, model_args=True):
        argv = ['run.py', action, '--manifest', str(self.root / 'split.csv'), '--root', str(self.root / 'images'),
                '--run', str(self.root / run_dir), '--device', 'cpu']
        if action == 'train' and model_args:
            argv += ['--model', 'smoke', '--epochs', '3', '--batch', '4', '--condition', CONDITIONS[-1],
                     '--random-init']
        with mock.patch.object(sys, 'argv', argv + list(extra)):
            run.main()
        return self.root / run_dir

    def test_train_validate_test_roundtrip(self):
        folder = self.main('train')
        self.main('validate')
        self.main('test')
        self.assertEqual((folder / 'validation' / 'predictions.csv').read_bytes(),
                         (folder / 'validate' / 'predictions.csv').read_bytes())
        self.assertEqual(json.loads((folder / 'validation' / 'metrics.json').read_text()),
                         json.loads((folder / 'validate' / 'metrics.json').read_text()))
        out = json.loads((folder / 'test' / 'metrics.json').read_text())
        self.assertEqual(sum(map(sum, out['confusion'])), sum(r['split'] == 'test' for r in self.rows))
        with (folder / 'test' / 'predictions.csv').open() as f:
            header = next(csv.reader(f))
        self.assertEqual(header, ['id', 'true', 'pred', *['p_' + k for k in CLASSES]])

    def test_checkpoint_is_first_best_validation_epoch(self):
        folder = self.main('train')
        history = json.loads((folder / 'history.json').read_text())
        accuracies = [h['val_accuracy'] for h in history]
        first_best = accuracies.index(max(accuracies)) + 1
        lock = json.loads((folder / 'complete.json').read_text())
        self.assertEqual(lock['epoch'], first_best)
        self.assertEqual(lock['validation_accuracy'], max(accuracies))
        self.assertEqual(len(history), 3)
        self.assertEqual(lock['checkpoint_sha256'], digest(folder / 'best.safetensors'))

    def test_training_never_touches_test_rows(self):
        seen = []

        class Recording(run.Images):
            def __getitem__(self, i):
                out = super().__getitem__(i)
                seen.append((out[2], self.rows[i]['split']))
                return out

        with mock.patch.object(run, 'Images', Recording):
            self.main('train')
        self.assertTrue(seen)
        self.assertEqual({s for _, s in seen}, {'train', 'val'})
        test_ids = {r['id'] for r in self.rows if r['split'] == 'test'}
        self.assertFalse(test_ids & {i for i, _ in seen})

    def test_same_seed_reproduces_validation_predictions(self):
        a = self.main('train', 'run-a')
        b = self.main('train', 'run-b')
        self.assertEqual((a / 'validation' / 'predictions.csv').read_bytes(),
                         (b / 'validation' / 'predictions.csv').read_bytes())
        self.assertEqual(json.loads((a / 'history.json').read_text()), json.loads((b / 'history.json').read_text()))

    def test_locked_run_rejects_changes(self):
        folder = self.main('train')
        with (folder / 'best.safetensors').open('ab') as f:
            f.write(b'0')
        with self.assertRaises(ValueError):
            self.main('test')
        other = self.main('train', 'run-b')
        rows = load(self.root / 'split.csv')
        rows[0]['box'] = '2 2 14 17'
        (self.root / 'split.csv').unlink()
        write_rows(self.root / 'split.csv', rows)
        with self.assertRaises(ValueError):
            self.main('test', 'run-b')
        self.assertTrue(other.exists())

    def test_existing_run_directory_is_never_overwritten(self):
        self.main('train')
        with self.assertRaises(FileExistsError):
            self.main('train')

    def test_validation_export_is_never_overwritten(self):
        self.main('train')
        self.main('validate')
        with self.assertRaises(FileExistsError):
            self.main('validate')

    def test_nonfinite_loss_stops_training(self):
        class Broken(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(1))

            def forward(self, x):
                return self.w * float('nan') + torch.zeros(x.shape[0], len(CLASSES))

        with mock.patch.object(run, 'build', lambda *args: Broken()):
            with self.assertRaises(FloatingPointError):
                self.main('train')

    def test_config_records_provenance(self):
        folder = self.main('train')
        config = json.loads((folder / 'config.json').read_text())
        self.assertEqual(config['manifest_sha256'], digest(self.root / 'split.csv'))
        self.assertEqual(config['classes'], list(CLASSES))
        self.assertEqual(config['seed'], 42)
        self.assertEqual(config['epochs'], 3)
        for package in ('torch', 'torchvision', 'timm', 'safetensors'):
            self.assertIn(package, config['packages'])
        train_rows = [r for r in self.rows if r['split'] == 'train']
        if len(CLASSES) == 5:
            self.assertEqual(config['class_weights'], weights(train_rows).tolist())
        else:
            self.assertIsNone(config['class_weights'])

    def test_option_validation(self):
        base = dict(model='smoke', variant='text', condition=CONDITIONS[-1], epochs=2, optimizer=None, lr=None,
                    decay=None, batch=None, depth=None, seed=1, random_init=True, schedule='cosine',
                    smoothing=0., rebalance=False)

        def options(**change):
            return run.options(argparse.Namespace(**{**base, **change}))

        self.assertEqual(options()['optimizer'], 'adamw')
        for bad in (dict(epochs=0), dict(batch=0), dict(lr=-1.), dict(decay=-1.), dict(variant='concat'),
                    dict(depth='head')):
            with self.assertRaises(ValueError, msg=str(bad)):
                options(**bad)
        if len(CLASSES) != 5:
            with self.assertRaises(ValueError):
                options(rebalance=True)

    def test_warmup_cosine_schedule(self):
        param = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([param], lr=1.0)
        sched = run.scheduler_for(opt, dict(schedule='cosine', epochs=100))
        rates = []
        for _ in range(100):
            rates.append(opt.param_groups[0]['lr'])
            opt.step()
            sched.step()
        self.assertEqual([round(r, 6) for r in rates[:5]], [.2, .4, .6, .8, 1.0])
        self.assertAlmostEqual(rates[5], .5 * (1 + math.cos(math.pi / 95)), places=6)
        self.assertAlmostEqual(rates[-1], 0., places=6)
        self.assertTrue(all(a >= b for a, b in zip(rates[4:], rates[5:])))

    def test_other_schedules_build(self):
        param = torch.nn.Parameter(torch.zeros(1))
        for name in ('step', 'plateau'):
            opt = torch.optim.SGD([param], lr=1.0)
            sched = run.scheduler_for(opt, dict(schedule=name, epochs=9))
            self.assertIsNotNone(sched)

    @unittest.skipUnless(len(CLASSES) == 5, 'rebalance option is WBC only')
    def test_rebalance_expands_training_only(self):
        folder = self.main('train', 'balanced', '--rebalance')
        config = json.loads((folder / 'config.json').read_text())
        train = sum(r['split'] == 'train' for r in self.rows)
        self.assertGreater(config['training_draws'], train)
        self.assertTrue(config['rebalance'])
        self.main('test', 'balanced')

    @unittest.skipUnless(len(CLASSES) == 5, 'rebalance option is WBC only')
    def test_rebalance_requires_raabin_source(self):
        rows = load(self.root / 'split.csv')
        for r in rows:
            r['source'] = 'other'
        (self.root / 'split.csv').unlink()
        write_rows(self.root / 'split.csv', rows)
        with self.assertRaises(ValueError):
            self.main('train', 'x', '--rebalance')


if __name__ == '__main__':
    unittest.main()
