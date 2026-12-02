import unittest
from rebalance import training_draws
from study import CLASSES


class BalanceTest(unittest.TestCase):
    def test_training_only(self):
        rows=[dict(id=f'{k}-{i}',label=label,source='raabin',split='train')
              for k,label in enumerate(CLASSES) for i in range(10)]
        out=training_draws(rows,42)
        self.assertGreater(len(out),len(rows))
        self.assertEqual(out,training_draws(rows,42))
        with self.assertRaises(ValueError):
            training_draws(rows+[dict(rows[0],split='val')],42)

    def test_source_metric_join(self):
        import hashlib
        from by_source import breakdown
        rows=[]
        for source in ('pbc','raabin'):
            for split in ('train','val','test'):
                for label in CLASSES:
                    key='-'.join((source,split,label))
                    rows.append(dict(id=key,path=key,label=label,source=source,group=key,
                                     sha256=hashlib.sha256(key.encode()).hexdigest(),split=split,box=''))
        pred=[dict(id=r['id'],true=r['label'],**{'p_'+k:str(float(k==r['label'])) for k in CLASSES})
              for r in rows if r['split']=='test']
        scores=breakdown(rows,pred)
        self.assertEqual(scores['raabin']['macro_f1'],1.)
        self.assertEqual(scores['pbc']['accuracy'],1.)
        with self.assertRaises(ValueError):
            breakdown(rows,pred[1:])
