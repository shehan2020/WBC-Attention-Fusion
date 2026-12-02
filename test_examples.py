"""The documented example metadata file must be accepted by the importer once matching files exist."""
import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from import_data import ingest
from protocol import CLASSES
from vision import image_for

EXAMPLE = Path(__file__).with_name('examples') / 'source_map.example.csv'


class ExampleMetadata(unittest.TestCase):
    def test_example_rows_import_and_crops_are_valid(self):
        with EXAMPLE.open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 6)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for i, row in enumerate(rows):
                target = root / row['path']
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (640, 480), (i * 30 % 255, 90, 160)).save(target)
            imported = ingest(root, EXAMPLE)
            self.assertEqual({r['label'] for r in imported} - set(CLASSES), set())
            self.assertEqual(len(imported), len(rows))
            self.assertTrue(all(r['id'].startswith('ex-') for r in imported))
            for r in imported:
                if r['box']:
                    crop = image_for(root / r['path'], r['box'], 'crop-processed')
                    left, top, right, bottom = map(int, r['box'].split())
                    self.assertEqual(crop.size, (right - left, bottom - top))

    def test_example_uses_only_pseudonymous_identifiers(self):
        text = EXAMPLE.read_text()
        self.assertNotIn('\\', text)
        self.assertNotIn('@', text)
        for row in csv.DictReader(text.splitlines()):
            self.assertRegex(row['group'], r'^(subject|slide)-\d{4}$')


if __name__ == '__main__':
    unittest.main()
