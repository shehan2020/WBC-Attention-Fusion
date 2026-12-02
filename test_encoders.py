"""Opt-in checks of the fine-tuning depth policies on every real encoder (random weights, no network)."""
import gc
import os
import unittest

import torch
from torch import nn

from encoders import Encoder, Single, frozen_eval, tune_depth
from model import build
from study import MODELS

HEAVY = unittest.skipUnless(os.environ.get('TEST_BACKBONES') == '1', 'Set TEST_BACKBONES=1 for all real encoders')
SINGLE_KINDS = [m for m in MODELS if m not in ('proposed', 'concatnext')]


@HEAVY
class DepthPolicies(unittest.TestCase):
    def kinds(self):
        proposed = build('proposed', False, 'text')
        extra = [b.kind for b in getattr(proposed, 'branches', [])]
        del proposed
        gc.collect()
        return list(dict.fromkeys(SINGLE_KINDS + extra))

    def test_head_last_and_full_policies_on_every_encoder(self):
        for kind in self.kinds():
            with self.subTest(kind=kind):
                model = Single(Encoder(kind, False), 3)
                branch = model.branches[0]
                last = {id(p) for p in branch.last_block().parameters()}
                self.assertTrue(last, 'last_block has parameters')
                self.assertIsInstance(branch.last_block(), nn.Module)
                tune_depth(model, 'head')
                self.assertFalse(any(p.requires_grad for p in branch.parameters()))
                self.assertTrue(all(p.requires_grad for p in model.classifier.parameters()))
                tune_depth(model, 'last')
                trainable = {id(p) for p in branch.parameters() if p.requires_grad}
                self.assertEqual(trainable, last)
                model.train()
                frozen_eval(model)
                self.assertTrue(branch.last_block().training)
                tune_depth(model, 'full')
                self.assertTrue(all(p.requires_grad for p in branch.parameters()))
                del model
                gc.collect()

    def test_frozen_encoder_receives_no_gradient(self):
        model = Single(Encoder(SINGLE_KINDS[-1], False), 2)
        tune_depth(model, 'head')
        model.train()
        frozen_eval(model)
        loss = model(torch.rand(1, 3, 224, 224)).sum()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.branches[0].parameters()))
        self.assertTrue(all(p.grad is not None for p in model.classifier.parameters()))


if __name__ == '__main__':
    unittest.main()
