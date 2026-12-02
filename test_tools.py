"""In-process tests for the command-line tools: protocol.py, import_data.py and benchmark.py.

Synthetic images only. These check software behaviour, not scientific performance.
"""
import contextlib
import csv
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import benchmark
from import_data import ingest
from protocol import CLASSES, audit, digest, index, load, write_rows
from study import CONDITIONS
import run
from test_run import make_dataset

SOURCES = ('siteA', 'siteB')


def make_two_sources(root, per_class=12):
    for s, source in enumerate(SOURCES):
        for k, label in enumerate(CLASSES):
            for i in range(per_class):
                f = root / 'images' / source / label / f'{i}.png'
                f.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (16, 20), (i * 7 % 255, k * 40, 60 + s * 50)).save(f)


def run_cli(script, *args):
    out = io.StringIO()
    with mock.patch.object(sys, 'argv', [script, *map(str, args)]), contextlib.redirect_stdout(out):
        runpy.run_path(script, run_name='__main__')
    return out.getvalue()


class ProtocolCli(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        make_two_sources(self.root, per_class=40)
        self.images = self.root / 'images'

    def cli(self, action, *args):
        return run_cli('protocol.py', action, '--root', self.images, *args)

    def test_full_command_chain(self):
        self.cli('index', '--out', self.root / 'raw.csv')
        self.cli('split', '--manifest', self.root / 'raw.csv', '--out', self.root / 'fixed.csv', '--seed', 7)
        self.cli('audit', '--manifest', self.root / 'fixed.csv')
        self.cli('subset', '--manifest', self.root / 'fixed.csv', '--source', SOURCES[0], '--out', self.root / 'a.csv')
        self.cli('loso', '--manifest', self.root / 'raw.csv', '--source', SOURCES[1], '--out', self.root / 'loso.csv')
        self.cli('folds', '--manifest', self.root / 'fixed.csv', '--out', self.root / 'cv')
        subset = load(self.root / 'a.csv')
        self.assertEqual({r['source'] for r in subset}, {SOURCES[0]})
        self.assertTrue(all(r['split'] for r in subset))
        loso = load(self.root / 'loso.csv')
        self.assertEqual({r['source'] for r in loso if r['split'] == 'test'}, {SOURCES[1]})
        self.assertFalse({r['id'] for r in loso if r['split'] == 'test'} &
                         {r['id'] for r in loso if r['split'] != 'test'})
        self.assertEqual(len(list((self.root / 'cv').glob('fold-*.csv'))), 5)
        audit(load(self.root / 'fixed.csv'), self.images, split=True, verify=True)

    def test_same_seed_same_manifest_bytes(self):
        self.cli('index', '--out', self.root / 'raw.csv')
        for name in ('x', 'y'):
            self.cli('split', '--manifest', self.root / 'raw.csv', '--out', self.root / f'{name}.csv', '--seed', 5)
        self.assertEqual((self.root / 'x.csv').read_bytes(), (self.root / 'y.csv').read_bytes())
        self.cli('split', '--manifest', self.root / 'raw.csv', '--out', self.root / 'z.csv', '--seed', 6)
        self.assertNotEqual((self.root / 'x.csv').read_bytes(), (self.root / 'z.csv').read_bytes())

    def test_manifest_is_never_overwritten(self):
        self.cli('index', '--out', self.root / 'raw.csv')
        with self.assertRaises(FileExistsError):
            self.cli('index', '--out', self.root / 'raw.csv')

    def test_missing_arguments_are_rejected(self):
        for args in (('split', '--root', self.images), ('audit', '--root', self.images),
                     ('loso', '--root', self.images, '--manifest', self.root / 'm.csv', '--out', self.root / 'o')):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                with mock.patch.object(sys, 'argv', ['protocol.py', *map(str, args)]):
                    runpy.run_path('protocol.py', run_name='__main__')

    def test_tampered_image_is_caught_by_audit_command(self):
        self.cli('index', '--out', self.root / 'raw.csv')
        victim = next(self.images.rglob('*.png'))
        with victim.open('ab') as f:
            f.write(b'tamper')
        with self.assertRaises(ValueError):
            self.cli('audit', '--manifest', self.root / 'raw.csv')


class ImportCli(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        make_two_sources(self.root)
        self.images = self.root / 'images'
        self.rows = index(self.images)

    def metadata(self, rows, fields=('path', 'label', 'source', 'group', 'box', 'split')):
        path = self.root / 'meta.csv'
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_import_keeps_provider_groups_boxes_and_ids(self):
        rows = [dict(r, group=f'patient-{i // 2}', box='1 1 14 17') for i, r in enumerate(self.rows)]
        got = ingest(self.images, self.metadata(rows))
        self.assertEqual([r['group'] for r in got], [r['group'] for r in rows])
        self.assertEqual({r['box'] for r in got}, {'1 1 14 17'})
        self.assertEqual([r['sha256'] for r in got], [r['sha256'] for r in self.rows])

    def test_blank_group_falls_back_to_file_hash(self):
        rows = [dict(r, group='') for r in self.rows]
        got = ingest(self.images, self.metadata(rows))
        self.assertEqual([r['group'] for r in got], [r['sha256'] for r in got])

    def test_missing_columns_and_path_escape_are_rejected(self):
        with self.assertRaises(ValueError):
            ingest(self.images, self.metadata(self.rows, fields=('path', 'label')))
        bad = [dict(self.rows[0], path='../escape.png')] + self.rows[1:]
        with self.assertRaises(ValueError):
            ingest(self.images, self.metadata(bad))

    def test_split_bearing_import_requires_every_partition(self):
        rows = [dict(r, split='train') for r in self.rows]
        with self.assertRaises(ValueError):
            ingest(self.images, self.metadata(rows))

    def test_command_line_writes_manifest(self):
        out = self.root / 'imported.csv'
        run_cli('import_data.py', '--root', self.images, '--metadata', self.metadata(self.rows), '--out', out)
        self.assertEqual(len(load(out)), len(self.rows))
        self.assertEqual({r['label'] for r in load(out)}, set(CLASSES))


class BenchmarkCli(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        make_dataset(self.root)

    def main(self, action):
        argv = ['run.py', action, '--manifest', str(self.root / 'split.csv'), '--root', str(self.root / 'images'),
                '--run', str(self.root / 'run'), '--device', 'cpu', '--model', 'smoke', '--epochs', '1',
                '--batch', '4', '--condition', CONDITIONS[-1], '--random-init']
        with mock.patch.object(sys, 'argv', argv):
            run.main()
        return self.root / 'run'

    def bench(self, *extra, run_dir='run'):
        out = io.StringIO()
        argv = ['benchmark.py', '--run', str(self.root / run_dir), '--repeats', '2', *extra]
        with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(out):
            benchmark.main()
        return json.loads(out.getvalue())

    def test_benchmark_reports_measured_fields(self):
        self.main('train')
        report = self.bench()
        self.assertEqual(report['model'], 'smoke')
        self.assertEqual(report['parameters'], 4 * len(CLASSES))
        self.assertEqual(report['repeats'], 2)
        self.assertGreater(report['images_per_second'], 0)
        self.assertGreater(report['median_batch_ms'], 0)
        self.assertIsNone(report['peak_allocated_bytes'])
        self.assertEqual(self.bench('--batch', '3')['batch'], 3)

    def test_benchmark_rejects_bad_arguments_and_changed_checkpoint(self):
        folder = self.main('train')
        with self.assertRaises(ValueError):
            self.bench('--precision', 'fp16')
        with self.assertRaises(ValueError):
            self.bench('--batch', '0')
        with (folder / 'best.safetensors').open('ab') as f:
            f.write(b'0')
        with self.assertRaises(ValueError):
            self.bench()

    def test_manifest_digest_matches_locked_config(self):
        folder = self.main('train')
        config = json.loads((folder / 'config.json').read_text())
        self.assertEqual(config['manifest_sha256'], digest(self.root / 'split.csv'))
        self.assertEqual(CONDITIONS[-1], config['condition'])



if __name__ == '__main__':
    unittest.main()
