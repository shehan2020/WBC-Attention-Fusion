import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from import_data import ingest
from protocol import CLASSES, audit, folds, index, load, assign


class PublicCommands(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for k,c in enumerate(CLASSES):
            for i in range(35):
                f=self.root/'inputs'/'source'/c/f'{i}.png'
                f.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(16,16),(k,i,200)).save(f)

    def cli(self,action,*args):
        return subprocess.run([sys.executable,'protocol.py',action,'--root',str(self.root/'inputs'),*map(str,args)],
                              check=True,capture_output=True)

    def test_split_fold_and_audit(self):
        raw,split=self.root/'raw.csv',self.root/'split.csv'
        self.cli('index','--out',raw)
        self.cli('split','--manifest',raw,'--out',split)
        self.cli('audit','--manifest',split)
        self.cli('folds','--manifest',split,'--out',self.root/'folds')
        held=set()
        for f in sorted((self.root/'folds').glob('*.csv')):
            rows=load(f)
            audit(rows,self.root/'inputs',split=True,verify=True)
            test={r['id'] for r in rows if r['split']=='test'}
            self.assertFalse(held & test)
            held|=test
        self.assertEqual(held,{r['id'] for r in load(split) if r['split']!='test'})

    def test_import_metadata_and_tamper(self):
        rows=index(self.root/'inputs')
        meta=self.root/'meta.csv'
        with meta.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['path','source','label','group'],extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        got=ingest(self.root/'inputs',meta)
        self.assertEqual(got,rows)
        with (self.root/'inputs'/rows[0]['path']).open('ab') as f:
            f.write(b'changed')
        with self.assertRaises(ValueError):
            audit(rows,self.root/'inputs',verify=True)

    def test_model_presets(self):
        from study import MODELS,PRESETS
        self.assertEqual(set(MODELS),set(PRESETS))
        self.assertTrue(all(v[1]>0 and v[3]>=1 for v in PRESETS.values()))

    def test_known_bad_inputs(self):
        rows=index(self.root/'inputs')
        for change in (dict(label='unknown'),dict(sha256='x'),dict(id='')):
            with self.assertRaises(ValueError):
                audit([dict(rows[0],**change)])
        with self.assertRaises(ValueError):
            audit(rows+[rows[0]])
        with self.assertRaises(ValueError):
            assign(rows,42,.9,.15)
        with self.assertRaises(ValueError):
            list(folds(rows,42))
