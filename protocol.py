"""Portable CSV manifests. Group values must be globally unique to a patient/parent family."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from study import CLASSES

FIELDS = ('id', 'path', 'label', 'source', 'group', 'sha256', 'split', 'box')
EXT = {'.png', '.jpeg', '.jpg', '.bmp', '.tif', '.tiff'}


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(f.read()).hexdigest()


def path_in(root, relative):
    root = Path(root).resolve()
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts or not relative.strip():
        raise ValueError(f'Invalid relative path: {relative}')
    result = (root / p).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Path leaves data root')
    return result


def index(root):
    root = Path(root)
    rows = []
    for p in sorted(root.glob('*/*/*')):
        if p.suffix.lower() not in EXT or not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        source, label, _ = p.relative_to(root).parts
        if label not in CLASSES:
            raise ValueError(f'Unexpected class directory {label}')
        sha = digest(path_in(root, rel))
        key = hashlib.sha256(rel.encode()).hexdigest()[:20]
        rows.append(dict(id=key, path=rel, label=label, source=source, group=sha,
                         sha256=sha, split='', box=''))
    audit(rows, root)
    return rows


def load(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f'Expected CSV header {FIELDS}')
        return list(reader)


def write_rows(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def audit(rows, root=None, split=False, verify=False):
    if not rows:
        raise ValueError('Empty manifest')
    if len({r['id'] for r in rows}) != len(rows) or len({r['path'] for r in rows}) != len(rows):
        raise ValueError('Repeated image ID or path')
    seen = {}
    labels_for_hash = {}
    for r in rows:
        if any(not r[k] for k in FIELDS if k not in ('split','box')) or r['label'] not in CLASSES:
            raise ValueError('Missing field or unknown label')
        h = r['sha256']
        if len(h) != 64 or any(c not in '0123456789abcdef' for c in h):
            raise ValueError('Invalid SHA-256')
        if labels_for_hash.setdefault(h, r['label']) != r['label']:
            raise ValueError('Identical bytes with conflicting labels')
        if root is not None:
            p = path_in(root, r['path'])
            if not p.is_file() or (verify and digest(p) != h):
                raise ValueError(f'Missing or changed file {r["id"]}')
        if split:
            for field in ('group','sha256'):
                if seen.setdefault((field, r[field]), r['split']) != r['split']:
                    raise ValueError(f'Cross-partition {field}')
    if split:
        if {r['split'] for r in rows} != {'train','val','test'}:
            raise ValueError('Expected train, val and test')
        for role in ('train','val','test'):
            if {r['label'] for r in rows if r['split'] == role} != set(CLASSES):
                raise ValueError(f'{role} lacks class support')


def weights(rows):
    counts = Counter(r['label'] for r in rows)
    if any(not counts[c] for c in CLASSES):
        raise ValueError('Class absent from training')
    return np.array([len(rows)/(len(CLASSES)*counts[c]) for c in CLASSES], dtype='float32')


def select(rows, fraction, seed):
    """Choose a class-balanced held-out subset without breaking recorded groups."""
    rng = np.random.default_rng(seed)
    y = np.array([CLASSES.index(r['label']) for r in rows])
    g = np.array([r['group'] for r in rows])
    if not 0 < fraction < 1:
        raise ValueError('Fraction must be between zero and one')
    if len(set(g)) == len(rows):
        picks = []
        for label in range(len(CLASSES)):
            ix = rng.permutation(np.flatnonzero(y == label))
            if len(ix) < 2:
                raise ValueError('Insufficient class support')
            picks.extend(ix[:max(1, min(len(ix)-1, round(len(ix)*fraction)))])
        return set(picks)
    total = np.bincount(y, minlength=len(CLASSES))
    best = None
    for _, ix in GroupShuffleSplit(n_splits=256, test_size=fraction, random_state=seed).split(y, y, g):
        held = np.bincount(y[ix], minlength=len(CLASSES))
        if np.any(held == 0) or np.any(total == held):
            continue
        error = np.abs(held / total - fraction).mean()
        if best is None or error < best[0]:
            best = error, ix
    if best is None:
        raise ValueError('Insufficient independent groups for this split')
    return set(best[1])


def partition(rows, test, seed, val_share):
    dev = [r for i, r in enumerate(rows) if i not in test]
    valid = select(dev, val_share, seed)
    roles = {r['id']: ('val' if i in valid else 'train') for i, r in enumerate(dev)}
    out = [dict(r, split=roles.get(r['id'], 'test')) for r in rows]
    audit(out, split=True)
    return out


def assign(rows, seed, val=.15, test=.15):
    if min(val, test) <= 0 or val + test >= 1:
        raise ValueError('Invalid split fractions')
    if len({r['group'] for r in rows}) == len(rows):
        rng=np.random.default_rng(seed)
        roles={}
        for c in CLASSES:
            ids=[r['id'] for r in rows if r['label']==c]
            ix=rng.permutation(ids)
            n_train=round(len(ix)*(1-val-test))
            n_val=round(len(ix)*val)
            if min(n_train,n_val,len(ix)-n_train-n_val)<1:
                raise ValueError(f'Insufficient examples in {c}')
            for i,key in enumerate(ix):
                roles[key]='train' if i<n_train else 'val' if i<n_train+n_val else 'test'
        out=[dict(r,split=roles[r['id']]) for r in rows]
        audit(out,split=True)
        return out
    valid = select(rows, val, seed)
    rem = [r for i, r in enumerate(rows) if i not in valid]
    test_ids = {rem[i]['id'] for i in select(rem, test/(1-val), seed+1)}
    out = [dict(r, split=('val' if i in valid else 'test' if r['id'] in test_ids else 'train'))
           for i, r in enumerate(rows)]
    audit(out, split=True)
    return out


def cohorts(rows, source, seed):
    held = {i for i, r in enumerate(rows) if r['source'] == source}
    if not held or len(held) == len(rows):
        raise ValueError('Need held source and development sources')
    return partition(rows, held, seed, .15)


def folds(rows, seed):
    audit(rows, split=True)
    dev = [r for r in rows if r['split'] != 'test']
    y = [r['label'] for r in dev]
    groups = [r['group'] for r in dev]
    for i, (_, ix) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y,y,groups)):
        yield partition(dev, set(ix), seed+i, .15)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['index','split','audit','folds','loso','subset'])
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--source')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--val', type=float, default=.15)
    p.add_argument('--test', type=float, default=.15)
    a = p.parse_args()
    if a.action != 'index' and not a.manifest:
        p.error('--manifest is required')
    if a.action != 'audit' and not a.out:
        p.error('--out is required')
    if a.action in ('loso','subset') and not a.source:
        p.error('--source is required')
    rows = index(a.root) if a.action == 'index' else load(a.manifest)
    audit(rows, a.root, split=a.action in ('folds','audit'), verify=True)
    if a.action == 'folds':
        for n, part in enumerate(folds(rows, a.seed), 1):
            write_rows(a.out/f'fold-{n}.csv', part)
    elif a.action != 'audit':
        if a.action == 'split':
            rows = assign(rows, a.seed, a.val, a.test)
        elif a.action == 'loso':
            rows = cohorts(rows, a.source, a.seed)
        elif a.action == 'subset':
            rows = [r for r in rows if r['source']==a.source]
            audit(rows, split=all(r['split'] for r in rows))
        write_rows(a.out, rows)
    print(dict(Counter((r['source'], r['label'], r['split']) for r in rows)))
