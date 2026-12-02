"""Evaluate source subgroups of one locked combined-cohort test prediction export."""
import argparse
import csv
import json
from pathlib import Path
from protocol import CLASSES,audit,digest,load
from score import metrics


def breakdown(rows,pred):
    audit(rows,split=True)
    by_id={r['id']:r for r in rows if r['split']=='test'}
    if len(pred)!=len(by_id) or {r['id'] for r in pred}!=set(by_id):
        raise ValueError('Expected exactly one prediction per held-out image')
    groups={}
    for p in pred:
        row=by_id[p['id']]
        if row['label']!=p['true']:
            raise ValueError('Reference label mismatch')
        y,scores=groups.setdefault(row['source'],([],[]))
        y.append(CLASSES.index(row['label']))
        scores.append([float(p['p_'+k]) for k in CLASSES])
    return {s:metrics(y,p) for s,(y,p) in groups.items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    a=parser.parse_args()
    if digest(a.manifest)!=json.loads((a.run/'config.json').read_text())['manifest_sha256']:
        raise ValueError('Manifest differs from training configuration')
    with (a.run/'test'/'predictions.csv').open() as f:
        print(json.dumps(breakdown(load(a.manifest),list(csv.DictReader(f))),indent=2))
