"""Build a manifest from local provider files using reviewed labels and provenance."""
import argparse
import csv
import hashlib
from pathlib import Path
from protocol import audit, digest, path_in, write_rows


def ingest(root, csv_path):
    with open(csv_path,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        required={'path','label','source','group'}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f'Metadata requires {sorted(required)}')
        rows=[]
        for item in reader:
            p=path_in(root,item['path'])
            h=digest(p)
            identity=item.get('id') or hashlib.sha256(item['path'].encode()).hexdigest()[:20]
            rows.append(dict(id=identity,path=item['path'],label=item['label'],source=item['source'],
                             group=item['group'] or h,sha256=h,split=item.get('split') or '',
                             box=item.get('box') or ''))
    audit(rows,root,split=any(r['split'] for r in rows))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--metadata',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    write_rows(a.out,ingest(a.root,a.metadata))
