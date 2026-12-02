import numpy as np
from study import CLASSES

# Table 2, reference proportions for Raabin only.
RAW=(301,1066,3471,795,8891)
BALANCED=(2119,3041,3471,2688,5989)


def training_draws(rows,seed):
    if any(r['split']!='train' for r in rows):
        raise ValueError('Rebalancing requires a training-only population')
    rng=np.random.default_rng(seed)
    out=[r for r in rows if r['source']!='raabin']
    for label,raw,target in zip(CLASSES,RAW,BALANCED):
        pool=[r for r in rows if r['source']=='raabin' and r['label']==label]
        if not pool:
            continue
        n=max(1,round(len(pool)*target/raw))
        ix=(rng.choice(len(pool),n,replace=False) if n<=len(pool) else
            np.concatenate([np.arange(len(pool)),rng.choice(len(pool),n-len(pool),replace=True)]))
        out.extend(pool[i] for i in ix)
    return out
