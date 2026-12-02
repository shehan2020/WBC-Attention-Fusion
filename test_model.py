"""Offline fusion and public CLI integration tests; random tensors only."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from model import Fusion
from protocol import CLASSES, assign, index, write_rows
from study import CONDITIONS


class ModelTest(unittest.TestCase):
    def test_fusion_gradients(self):
        class Fake(nn.Module):
            def __init__(self):
                super().__init__()
                self.dim = 6
                self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3,6))
            def forward(self, x):
                return self.net(x)
        n = 2 if len(CLASSES)==2 else 3
        variants = ['text'] if n==2 else ['text','figure']
        for variant in variants:
            model = Fusion([Fake() for _ in range(n)], variant)
            logits = model(torch.rand(2,3,14,14))
            self.assertEqual(tuple(logits.shape), (2,len(CLASSES)))
            logits.sum().backward()
            self.assertTrue(all(b.net[-1].weight.grad is not None for b in model.branches))

    def test_cli_smoke(self):
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)
            for k, label in enumerate(CLASSES):
                for i in range(10):
                    f = p/'images'/'demo'/label/f'{i}.png'
                    f.parent.mkdir(parents=True,exist_ok=True)
                    Image.new('RGB',(16,20),(i,k,60)).save(f)
            rows = assign(index(p/'images'), 2)
            for r in rows:
                r['box']='1 1 14 17'
            write_rows(p/'split.csv',rows)
            base = [sys.executable,'run.py','--manifest',str(p/'split.csv'),'--root',str(p/'images'),
                    '--run',str(p/'run'),'--device','cpu']
            subprocess.run(base+['train','--model','smoke','--epochs','1','--batch','4',
                                 '--condition',CONDITIONS[-1],'--random-init'],check=True)
            subprocess.run(base+['validate'],check=True)
            selected=json.loads((p/'run'/'validation'/'metrics.json').read_text())
            restored=json.loads((p/'run'/'validate'/'metrics.json').read_text())
            self.assertEqual(selected,restored)
            self.assertEqual((p/'run'/'validation'/'predictions.csv').read_bytes(),
                             (p/'run'/'validate'/'predictions.csv').read_bytes())
            subprocess.run(base+['test'],check=True)
            out=json.loads((p/'run'/'test'/'metrics.json').read_text())
            self.assertEqual(sum(map(sum,out['confusion'])),sum(r['split']=='test' for r in rows))
