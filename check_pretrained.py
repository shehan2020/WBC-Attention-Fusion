"""Load every pretrained encoder a repository uses, run a real forward pass, record weight provenance.

Run from a repository root: python check_pretrained.py --out reports/pretrained_weights.json
Records source, cached file name and SHA-256 for each checkpoint so a scientific run can cite them.
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import timm
import torch
from torchvision import models as tv

from encoders import Encoder
from study import MODELS

TV_WEIGHTS = {
    'swin': tv.Swin_B_Weights.DEFAULT, 'swinv2': tv.Swin_V2_B_Weights.DEFAULT,
    'mobilenetv3': tv.MobileNet_V3_Large_Weights.DEFAULT, 'densenet121': tv.DenseNet121_Weights.DEFAULT,
    'vgg16': tv.VGG16_Weights.DEFAULT,
}
TIMM_NAMES = {
    'dinov2': 'vit_base_patch14_dinov2.lvd142m',
    'convnextv2': 'convnextv2_base.fcmae_ft_in22k_in1k', 'coatnet0': 'coatnet_0_rw_224.sw_in1k',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def provenance(kind):
    if kind in TV_WEIGHTS:
        w = TV_WEIGHTS[kind]
        path = Path(torch.hub.get_dir()) / 'checkpoints' / os.path.basename(w.url)
        return dict(source='torchvision', weights=str(w), url=w.url, file=path.name, sha256=sha256(path))
    if kind in TIMM_NAMES:
        from huggingface_hub import hf_hub_download
        cfg = timm.models.get_pretrained_cfg(TIMM_NAMES[kind])
        repo = cfg.hf_hub_id
        path = Path(hf_hub_download(repo, 'model.safetensors'))
        return dict(source='timm/huggingface', model=TIMM_NAMES[kind], repo=repo,
                    revision=path.parent.name, file=path.name, sha256=sha256(path))
    if kind == 'nasnetmobile':
        files = sorted(glob.glob(str(Path.home() / '.torch' / 'models' / 'nasnet*')))
        return dict(source='pytorchcv', model='nasnet_4a1056', files={Path(f).name: sha256(f) for f in files})
    raise ValueError(kind)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--only', nargs='*')
    a = p.parse_args()
    from model import build
    components = [b.kind for b in getattr(build('proposed', False, 'text'), 'branches', [])]
    kinds = list(dict.fromkeys([m for m in MODELS if m in TV_WEIGHTS or m in TIMM_NAMES or m == 'nasnetmobile']
                               + components))
    if a.only:
        kinds = [k for k in kinds if k in a.only]
    report = dict(python=platform.python_version(), torch=str(torch.__version__), timm=timm.__version__,
                  platform=platform.platform(), encoders={})
    x = torch.rand(2, 3, 224, 224)
    for kind in kinds:
        start = time.time()
        try:
            enc = Encoder(kind, True).eval()
            with torch.inference_mode():
                feats = enc(x)
            entry = dict(status='ok', feature_shape=list(feats.shape), finite=bool(torch.isfinite(feats).all()),
                         parameters=sum(q.numel() for q in enc.parameters()), **provenance(kind))
        except Exception as exc:  # report, do not hide
            entry = dict(status='failed', error=f'{type(exc).__name__}: {exc}')
        entry['seconds'] = round(time.time() - start, 1)
        report['encoders'][kind] = entry
        print(kind, entry['status'], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        json.dump(report, f, indent=2)
    return 0 if all(e['status'] == 'ok' for e in report['encoders'].values()) else 1


if __name__ == '__main__':
    sys.exit(main())
