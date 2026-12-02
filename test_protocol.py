import tempfile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np
from protocol import CLASSES, audit, assign, cohorts, index, load, path_in, weights, write_rows
from score import metrics


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for k, label in enumerate(CLASSES):
            for i in range(24):
                target = self.root / ('siteA' if i < 12 else 'siteB') / label / f'{i}.png'
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (12, 12), (k, i, 15)).save(target)
        self.rows = index(self.root)

    def test_roundtrip(self):
        rows = assign(self.rows, 9)
        self.assertEqual(assign(self.rows, 9), rows)
        target = self.root / 'fold.csv'
        write_rows(target, rows)
        self.assertEqual(load(target), rows)
        audit(rows, self.root, split=True)
        for role in ('train', 'val', 'test'):
            self.assertEqual(set(CLASSES), {r['label'] for r in rows if r['split'] == role})

    def test_rejects_leakage_and_path_escape(self):
        rows = assign(self.rows, 9)
        a = next(r for r in rows if r['split'] == 'train')
        b = next(r for r in rows if r['split'] == 'test')
        for field in ('group', 'sha256'):
            old, b[field] = b[field], a[field]
            with self.assertRaises(ValueError):
                audit(rows, self.root, split=True)
            b[field] = old
        for path in ('../outside.png', '/tmp/other.png'):
            with self.assertRaises(ValueError):
                path_in(self.root, path)

    def test_group_integrity(self):
        for i, row in enumerate(self.rows):
            row['group'] = f'family-{i//2}'
        rows = assign(self.rows, 12)
        audit(rows, self.root, split=True)
        self.assertEqual(len(rows), len(self.rows))

    def test_external_source(self):
        rows = cohorts(self.rows, 'siteB', 7)
        audit(rows, self.root, split=True)
        self.assertEqual({r['source'] for r in rows if r['split']=='test'}, {'siteB'})

    def test_fold_metrics_and_weights(self):
        y = np.arange(len(CLASSES))
        result = metrics(y, np.eye(len(y)))
        self.assertEqual(result['accuracy'], 1.0)
        self.assertEqual(result['macro_f1'], 1.0)
        self.assertEqual(np.array(result['confusion']).trace(), len(y))
        np.testing.assert_array_equal(weights(self.rows), np.ones(len(y)))
        with self.assertRaises(ValueError):
            weights(self.rows[:1])
