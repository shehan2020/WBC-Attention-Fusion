"""WBC-specific software tests: Table 2 arithmetic, rebalancing, the three-branch head, ConcatNeXt,
paired image conditions, source breakdown and consistency of the published reference numbers.

Synthetic data and random weights only. Tests marked TEST_BACKBONES build the full-size proposed model.
"""
import argparse
import csv
import gc
import json
import os
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

import by_source
import protocol
import rebalance
import run
from model import VARIANTS, ConcatNeXt, Fusion, build
from protocol import CLASSES, load
from study import CONDITIONS, MODELS, PRESETS
from test_tools import make_two_sources, run_cli
from vision import MEAN, STD, Images

HEAVY = unittest.skipUnless(os.environ.get('TEST_BACKBONES') == '1', 'Set TEST_BACKBONES=1 for full-size models')
README = Path(__file__).with_name('README.md').read_text(encoding='utf-8')
PBC = (1218, 3117, 1214, 1420, 3329)


def counts_row(row_name):
    line = next(l for l in README.splitlines() if l.startswith(f'| {row_name} |'))
    return [int(c.replace(',', '')) for c in re.findall(r'[\d,]{3,}', line)]


class Fake(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, dim))

    def forward(self, x):
        return self.net(x)


class TableTwo(unittest.TestCase):
    def test_published_counts_add_up(self):
        raw, balanced = rebalance.RAW, rebalance.BALANCED
        self.assertEqual(sum(PBC), 10298)
        # The paper prints 14,514 for this row, but its own class counts add up to 14,524 (a 10-image gap).
        self.assertEqual(sum(raw), 14524)
        self.assertEqual(sum(balanced), 17308)
        combined = [a + b for a, b in zip(PBC, balanced)]
        self.assertEqual(combined, [3337, 6158, 4685, 4108, 9318])
        self.assertEqual(sum(combined), 27606)

    def test_readme_table_matches_code_constants(self):
        self.assertEqual(counts_row('PBC-Normal')[:5], list(PBC))
        self.assertEqual(counts_row('Original Raabin-WBC')[:5], list(rebalance.RAW))
        self.assertEqual(counts_row('Rebalanced Raabin-WBC')[:5], list(rebalance.BALANCED))
        self.assertEqual(counts_row('Combined study cohort')[:5], [3337, 6158, 4685, 4108, 9318])

    def test_readme_discloses_the_raabin_total_discrepancy(self):
        self.assertIn('14,524', README)
        self.assertIn('14,514', README)

    def test_class_order_is_fixed(self):
        self.assertEqual(CLASSES, ('basophil', 'eosinophil', 'lymphocyte', 'monocyte', 'neutrophil'))


class RebalanceRecipe(unittest.TestCase):
    @staticmethod
    def pool(source, counts, split='train'):
        return [dict(id=f'{source}-{c}-{i}', label=c, source=source, split=split)
                for c, n in zip(CLASSES, counts) for i in range(n)]

    def test_full_raabin_pool_reaches_the_published_balanced_counts(self):
        rows = rebalance.training_draws(self.pool('raabin', rebalance.RAW), 42)
        got = Counter(r['label'] for r in rows)
        self.assertEqual([got[c] for c in CLASSES], list(rebalance.BALANCED))
        self.assertEqual(len(rows), 17308)

    def test_downsampling_never_repeats_and_oversampling_keeps_every_original(self):
        rows = rebalance.training_draws(self.pool('raabin', rebalance.RAW), 1)
        by_class = {c: [r['id'] for r in rows if r['label'] == c] for c in CLASSES}
        for c, raw, target in zip(CLASSES, rebalance.RAW, rebalance.BALANCED):
            ids = by_class[c]
            if target <= raw:
                self.assertEqual(len(set(ids)), len(ids))
            else:
                self.assertEqual(len(set(ids)), raw)

    def test_pbc_rows_are_untouched_and_combined_cohort_matches_table_two(self):
        pbc = self.pool('pbc', PBC)
        rows = rebalance.training_draws(pbc + self.pool('raabin', rebalance.RAW), 3)
        self.assertEqual([r for r in rows if r['source'] == 'pbc'], pbc)
        got = Counter(r['label'] for r in rows)
        self.assertEqual([got[c] for c in CLASSES], [3337, 6158, 4685, 4108, 9318])
        self.assertEqual(len(rows), 27606)

    def test_draws_depend_on_seed_only(self):
        pool = self.pool('raabin', rebalance.RAW)
        a, b = rebalance.training_draws(pool, 5), rebalance.training_draws(pool, 5)
        self.assertEqual(a, b)
        self.assertNotEqual([r['id'] for r in a], [r['id'] for r in rebalance.training_draws(pool, 6)])

    def test_validation_and_test_rows_are_rejected(self):
        for split in ('val', 'test'):
            with self.assertRaises(ValueError):
                rebalance.training_draws(self.pool('raabin', (3,) * 5) + self.pool('raabin', (1,) * 5, split), 0)

    def test_class_missing_from_the_pool_is_skipped_not_invented(self):
        rows = rebalance.training_draws(self.pool('raabin', (0, 10, 10, 10, 10)), 0)
        self.assertNotIn('basophil', {r['label'] for r in rows})


class ProposedHead(unittest.TestCase):
    @staticmethod
    def fused(variant='text'):
        return Fusion([Fake(30), Fake(40), Fake(50)], variant)

    def test_attention_sees_three_512_dimensional_branch_tokens(self):
        m = self.fused().eval()
        seen = []
        m.attn.register_forward_hook(lambda mod, inp, out: seen.append(tuple(inp[0].shape)))
        m(torch.rand(4, 3, 14, 14))
        self.assertEqual(seen, [(4, 3, 512)])
        self.assertEqual(m.attn.num_heads, 8)
        self.assertEqual([p.out_features for p in m.proj], [512, 512, 512])
        self.assertIsInstance(m.norm, nn.LayerNorm)

    def test_text_variant_follows_the_prose(self):
        m = self.fused('text')
        self.assertEqual(m.head[1].out_features, 8)
        self.assertEqual(m.head[-1].out_features, 5)
        self.assertEqual((m.head[0].p, m.head[3].p), (.35, .45))
        self.assertEqual(m.ff[1].out_features, 512)
        self.assertEqual(m.ff[3].p, .25)
        self.assertIsInstance(m.skip, nn.Identity)

    def test_figure_variant_follows_figure_two(self):
        m = self.fused('figure')
        self.assertEqual(m.head[1].out_features, 256)
        self.assertEqual(m.head[1].in_features, 256)
        self.assertEqual(m.skip.out_features, 256)
        self.assertEqual(m.ff[-1].out_features, 256)

    def test_residual_path_carries_the_attention_output_when_the_mlp_is_silent(self):
        m = self.fused('text').eval()
        x = torch.rand(2, 3, 14, 14)
        nn.init.zeros_(m.ff[1].weight)
        nn.init.zeros_(m.ff[1].bias)
        captured = []
        m.head.register_forward_hook(lambda mod, inp, out: captured.append(inp[0]))
        m(x)
        with torch.no_grad():
            tokens = torch.stack([p(b(x)) for p, b in zip(m.proj, m.branches)], dim=1)
            q = m.norm(tokens)
            z = tokens + m.attn(q, q, q, need_weights=False)[0]
        torch.testing.assert_close(captured[0], z.mean(1))

    def test_both_variants_emit_five_logits_and_train_every_branch(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                m = self.fused(variant)
                logits = m(torch.rand(3, 3, 14, 14))
                self.assertEqual(tuple(logits.shape), (3, 5))
                logits.sum().backward()
                for branch in m.branches:
                    self.assertTrue(all(p.grad is not None for p in branch.parameters()))

    def test_eval_mode_is_deterministic(self):
        m = self.fused().eval()
        x = torch.rand(2, 3, 14, 14)
        torch.testing.assert_close(m(x), m(x))


class ConcatNeXtBaseline(unittest.TestCase):
    def test_shapes_and_feature_width(self):
        m = ConcatNeXt().eval()
        self.assertEqual(m.fc.in_features, 2112)
        with torch.inference_mode():
            out = m(torch.rand(2, 3, 224, 224))
        self.assertEqual(tuple(out.shape), (2, 5))
        self.assertTrue(torch.isfinite(out).all())

    def test_every_stage_and_projection_receives_gradient(self):
        m = ConcatNeXt()
        m(torch.rand(2, 3, 224, 224)).sum().backward()
        self.assertEqual([n for n, p in m.named_parameters() if p.grad is None], [])

    def test_is_trained_from_scratch_by_policy(self):
        options = run.options(argparse.Namespace(
            model='concatnext', variant='text', condition=CONDITIONS[-1], epochs=1, optimizer=None, lr=None,
            decay=None, batch=None, depth=None, seed=1, random_init=False, schedule='cosine', smoothing=0.,
            rebalance=False))
        self.assertFalse(options['pretrained'])


class PairedConditions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        arr = np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8)
        Image.fromarray(arr).save(self.root / 'cell.png')
        self.row = dict(path='cell.png', box='5 8 45 36', id='x', label=CLASSES[0])

    def tensor(self, condition, row=None):
        return Images([row or self.row], self.root, condition, False)[0][0]

    @staticmethod
    def invert(z):
        return z * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)

    def test_minimal_and_processed_share_the_same_field_of_view(self):
        for framing in ('full', 'crop'):
            minimal, processed = self.tensor(f'{framing}-minimal'), self.tensor(f'{framing}-processed')
            torch.testing.assert_close(self.invert(processed), minimal, atol=1e-5, rtol=0)
            self.assertTrue(0 <= minimal.min() and minimal.max() <= 1)
            self.assertFalse(torch.allclose(processed, minimal))

    def test_crop_equals_manual_crop_then_bicubic_resize(self):
        with Image.open(self.root / 'cell.png') as im:
            manual = T.Compose([T.Resize((224, 224), interpolation=InterpolationMode.BICUBIC), T.ToTensor()])(
                im.convert('RGB').crop((5, 8, 45, 36)))
        torch.testing.assert_close(self.tensor('crop-minimal'), manual)
        self.assertFalse(torch.allclose(self.tensor('crop-minimal'), self.tensor('full-minimal')))

    def test_box_bounds_are_exclusive_and_checked(self):
        whole = dict(self.row, box='0 0 50 40')
        torch.testing.assert_close(self.tensor('crop-minimal', whole), self.tensor('full-minimal'))
        for bad in ('0 0 51 40', '5 8 5 36', '-1 0 10 10', '1 2 3', 'a b c d', ''):
            with self.assertRaises(ValueError, msg=bad):
                self.tensor('crop-minimal', dict(self.row, box=bad))

    def test_full_conditions_ignore_the_box(self):
        torch.testing.assert_close(self.tensor('full-minimal', dict(self.row, box='')), self.tensor('full-minimal'))

    def test_training_augmentation_is_seeded_and_evaluation_is_fixed(self):
        train = Images([self.row], self.root, 'crop-processed', True)
        torch.manual_seed(1)
        a = train[0][0]
        torch.manual_seed(1)
        b = train[0][0]
        torch.manual_seed(2)
        c = train[0][0]
        torch.testing.assert_close(a, b)
        self.assertFalse(torch.allclose(a, c))
        evaluation = Images([self.row], self.root, 'crop-processed', False)
        torch.testing.assert_close(evaluation[0][0], evaluation[0][0])

    def test_four_condition_ids_and_models(self):
        self.assertEqual(CONDITIONS, ('full-minimal', 'full-processed', 'crop-minimal', 'crop-processed'))
        self.assertEqual(len(MODELS) * len(CONDITIONS), 20)
        self.assertEqual(set(PRESETS), set(MODELS))


class SourceBreakdown(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        make_two_sources(self.root, per_class=40)
        rows = protocol.assign(protocol.index(self.root / 'images'), 3)
        for r in rows:
            r['box'] = '1 1 14 17'
        self.manifest = self.root / 'split.csv'
        protocol.write_rows(self.manifest, rows)
        self.rows = rows
        self.run_dir = self.root / 'run'
        common = ['--manifest', str(self.manifest), '--root', str(self.root / 'images'),
                  '--run', str(self.run_dir), '--device', 'cpu']
        train = ['--model', 'smoke', '--epochs', '1', '--batch', '8', '--condition', CONDITIONS[-1],
                 '--random-init']
        for action, extra in (('train', train), ('test', [])):
            with mock.patch.object(sys, 'argv', ['run.py', action, *common, *extra]):
                run.main()

    def test_subgroup_confusions_cover_every_test_image_once(self):
        out = json.loads(run_cli('by_source.py', '--manifest', self.manifest, '--run', self.run_dir))
        self.assertEqual(set(out), {'siteA', 'siteB'})
        test = Counter(r['source'] for r in self.rows if r['split'] == 'test')
        for source in out:
            self.assertEqual(sum(map(sum, out[source]['confusion'])), test[source])

    def test_changed_manifest_is_refused(self):
        rows = load(self.manifest)
        rows[0]['box'] = '2 2 14 17'
        self.manifest.unlink()
        protocol.write_rows(self.manifest, rows)
        with self.assertRaises(ValueError):
            run_cli('by_source.py', '--manifest', self.manifest, '--run', self.run_dir)

    def test_label_disagreement_between_manifest_and_predictions_is_refused(self):
        with (self.run_dir / 'test' / 'predictions.csv').open() as f:
            pred = list(csv.DictReader(f))
        pred[0]['true'] = next(c for c in CLASSES if c != pred[0]['true'])
        with self.assertRaises(ValueError):
            by_source.breakdown(load(self.manifest), pred)


class ReferenceNumbers(unittest.TestCase):
    @staticmethod
    def reported():
        with Path(__file__).with_name('reported.csv').open(newline='') as f:
            return list(csv.DictReader(f))

    def test_table_seven_macro_f1_is_the_mean_of_class_f1(self):
        f1 = [97.2, 97.5, 98.2, 95.8, 99.3]
        self.assertAlmostEqual(sum(f1) / 5, 97.6, places=6)
        self.assertIn('97.2, 97.5, 98.2, 95.8 and 99.3%', README)

    def test_reported_csv_matches_the_readme_table_for_the_proposed_model(self):
        rows = {(r['cohort'], r['condition']): r for r in self.reported() if r['model'] == 'proposed'}
        self.assertEqual(rows[('combined', 'crop-processed')]['accuracy_pct'], '97.9')
        self.assertEqual(rows[('combined', 'crop-processed')]['macro_f1_pct'], '97.6')
        self.assertEqual(rows[('pbc', 'as_summarized')]['accuracy_pct'], '99.3')
        self.assertEqual(rows[('raabin', 'as_summarized')]['macro_f1_pct'], '97.4')
        for line in ('| Combined, crop-processed | 97.9 | 97.6 |', '| PBC-Normal, dataset-specific | 99.3 | 99.1 |',
                     '| Raabin-WBC, dataset-specific | 97.1 | 97.4 |'):
            self.assertIn(line, README)

    def test_every_reported_row_is_labelled_with_a_paper_table(self):
        rows = self.reported()
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(r['paper_table'] in {'4', '5', '6', '7'} for r in rows))
        self.assertEqual(Counter(r['condition'] for r in rows if r['cohort'] == 'combined')['crop-processed'], 5)

    def test_known_paper_discrepancies_are_disclosed(self):
        self.assertIn("Table 4's cropped DINOv2 macro-F1 differs from Table 7", README)
        self.assertIn("Table 5's internal header names PBC-Normal", README)


@HEAVY
class FullSizeProposed(unittest.TestCase):
    def test_branch_order_widths_and_both_head_variants(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                m = build('proposed', False, variant)
                self.assertEqual([b.kind for b in m.branches], ['dinov2', 'densenet121', 'mobilenetv3'])
                self.assertEqual([b.dim for b in m.branches], [768, 1024, 960])
                m.train()
                logits = m(torch.rand(2, 3, 224, 224))
                self.assertEqual(tuple(logits.shape), (2, 5))
                logits.sum().backward()
                for branch in m.branches:
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                        for p in branch.parameters()))
                total = sum(p.numel() for p in m.parameters())
                self.assertGreater(total, 85e6)
                self.assertLess(total, 105e6)
                del m
                gc.collect()


if __name__ == '__main__':
    unittest.main()
