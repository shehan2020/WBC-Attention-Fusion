"""Opt-in real-architecture forward checks with random weights and no network access."""
import gc
import os
import unittest
import torch
from model import build
from study import CLASSES, MODELS


@unittest.skipUnless(os.environ.get('TEST_BACKBONES')=='1','Set TEST_BACKBONES=1 for all real encoders')
class BackboneContract(unittest.TestCase):
    def test_all_models(self):
        with torch.inference_mode():
            for kind in MODELS:
                with self.subTest(model=kind):
                    model=build(kind,False,'text').eval()
                    logits=model(torch.zeros(1,3,224,224))
                    self.assertEqual(tuple(logits.shape),(1,len(CLASSES)))
                    self.assertTrue(torch.isfinite(logits).all())
                    del model
                    gc.collect()
