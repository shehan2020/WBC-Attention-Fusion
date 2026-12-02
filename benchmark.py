"""Measure forward latency and throughput on the machine executing the command."""
import argparse
import json
import platform
import time
from pathlib import Path
from statistics import median
import torch
from safetensors.torch import load_file
from model import build
from protocol import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--precision',choices=['fp32','fp16'],default='fp32')
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--repeats',type=int,default=50)
    a=p.parse_args()
    if min(a.batch,a.repeats)<1 or (a.device=='cpu' and a.precision=='fp16'):
        raise ValueError('Use positive sizes and CUDA for FP16')
    c=json.loads((a.run/'config.json').read_text())
    ckpt=a.run/'best.safetensors'
    lock=json.loads((a.run/'complete.json').read_text())
    if digest(ckpt)!=lock['checkpoint_sha256'] or digest(a.run/'config.json')!=lock['config_sha256']:
        raise ValueError('Checkpoint/config mismatch')
    model=build(c['model'],False,c['variant']).to(a.device).eval()
    model.load_state_dict(load_file(str(ckpt)))
    x=torch.zeros(a.batch,3,224,224,device=a.device)
    if a.precision=='fp16':
        model.half()
        x=x.half()
    def sync():
        if a.device=='cuda':
            torch.cuda.synchronize()
    with torch.inference_mode():
        for _ in range(10):
            model(x)
        sync()
        if a.device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(a.repeats):
            start=time.perf_counter()
            model(x)
            sync()
            times.append(time.perf_counter()-start)
    print(json.dumps(dict(model=c['model'],hardware=torch.cuda.get_device_name() if a.device=='cuda' else platform.machine(),
         torch_version=str(torch.__version__),precision=a.precision,batch=a.batch,repeats=a.repeats,
         parameters=sum(p.numel() for p in model.parameters()),median_batch_ms=1000*median(times),
         images_per_second=a.batch*len(times)/sum(times),peak_allocated_bytes=torch.cuda.max_memory_allocated() if a.device=='cuda' else None),
         indent=2))


if __name__=='__main__':
    main()
