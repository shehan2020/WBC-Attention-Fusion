import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
    matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
from study import CLASSES


def metrics(y, probs):
    y, probs = np.asarray(y), np.asarray(probs)
    k = len(CLASSES)
    if (probs.shape != (len(y), k) or not np.isfinite(probs).all()
            or np.any(probs < 0) or not np.allclose(probs.sum(1), 1, atol=1e-5)):
        raise ValueError('Expected finite normalized probabilities')
    if set(y) != set(range(k)):
        raise ValueError('Missing class support')
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(k))
    p,r,f,s = precision_recall_fscore_support(y, pred, labels=range(k), zero_division=0)
    out = dict(accuracy=float(accuracy_score(y,pred)), balanced_accuracy=float(balanced_accuracy_score(y,pred)),
               macro_f1=float(f.mean()), macro_precision=float(p.mean()), macro_recall=float(r.mean()),
               mcc=float(matthews_corrcoef(y,pred)), confusion=cm.tolist(), classes=list(CLASSES),
               by_class={c:dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i]))
                         for i,c in enumerate(CLASSES)})
    if k==2:
        out.update(sensitivity=float(r[1]), specificity=float(r[0]), auroc=float(roc_auc_score(y,probs[:,1])))
    else:
        out['macro_ovr_auroc'] = float(roc_auc_score(y,probs,multi_class='ovr',average='macro'))
    return out
