"""Fit on train, select by validation accuracy, and evaluate a locked checkpoint separately."""
import argparse
import csv
import json
import math
import os
import platform
import random
import tempfile
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from safetensors.torch import load_file, save_file
from encoders import frozen_eval, tune_depth
from model import VARIANTS, build
from protocol import CLASSES, audit, digest, load, weights
from score import metrics
from study import CONDITIONS, MODELS, PRESETS
from vision import Images


def dump(path, obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def options(a):
    opt,lr,wd,batch,depth=PRESETS.get(a.model,('adamw',1e-4,.01,8,'full'))
    config=dict(model=a.model, variant=a.variant, condition=a.condition, epochs=a.epochs,
                optimizer=a.optimizer or opt, lr=lr if a.lr is None else a.lr,
                decay=wd if a.decay is None else a.decay,batch=batch if a.batch is None else a.batch,
                depth=a.depth or depth,seed=a.seed, pretrained=not a.random_init,
                schedule=a.schedule,smoothing=a.smoothing,rebalance=a.rebalance)
    if a.model!='proposed' and a.variant!='text':
        raise ValueError('Fusion variants require --model proposed')
    if a.model in ('concatnext','smoke'):
        config['pretrained']=False
    if a.model in ('concatnext','smoke') and config['depth']!='full':
        raise ValueError('Use full training with this architecture')
    if a.rebalance and len(CLASSES)!=5:
        raise ValueError('Rebalance option is for WBC only')
    if min(config['epochs'],config['batch'],config['lr'])<=0 or config['decay']<0:
        raise ValueError('Invalid training hyperparameters')
    return config


def loader(rows,root,c,training):
    dataset=Images(rows,root,c['condition'],training)
    return DataLoader(dataset,batch_size=c['batch'],shuffle=training,num_workers=0,
                      generator=torch.Generator().manual_seed(c['seed']))


def scheduler_for(opt,c):
    if c['schedule']=='plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=3)
    if c['schedule']=='step':
        return torch.optim.lr_scheduler.StepLR(opt,max(1,c['epochs']//3),gamma=.1)
    warm=min(5,c['epochs'])
    def factor(t):
        if t < warm:
            return (t+1)/warm
        return .5*(1+math.cos(math.pi*(t-warm+1)/max(1,c['epochs']-warm)))
    return torch.optim.lr_scheduler.LambdaLR(opt,factor)


@torch.inference_mode()
def evaluate(model,batches,device,loss_fn):
    model.eval()
    ids,truth,prob=[],[],[]
    loss_sum=denom=0.
    for x,y,keys in batches:
        y=y.to(device)
        logits=model(x.to(device)).float()
        mass=len(y) if loss_fn.weight is None else loss_fn.weight[y].sum().item()
        loss_sum+=loss_fn(logits,y).item()*mass
        denom+=mass
        ids.extend(keys)
        truth.extend(y.cpu().tolist())
        prob.extend(logits.softmax(1).cpu().tolist())
    out=metrics(truth,prob)
    out['loss']=loss_sum/denom
    return out,ids,truth,prob


def store_eval(folder, result):
    scores,ids,truth,probs=result
    if folder.exists():
        raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage=Path(tmp)/'result'
        stage.mkdir()
        dump(stage/'metrics.json',scores)
        with (stage/'predictions.csv').open('x',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['id','true','pred',*['p_'+k for k in CLASSES]])
            for key,y,p in zip(ids,truth,probs):
                writer.writerow([key,CLASSES[y],CLASSES[int(np.argmax(p))],*p])
        stage.rename(folder)


def fit(rows,root,folder,c,device,manifest_hash):
    seed_all(c['seed'])
    train=[r for r in rows if r['split']=='train']
    val=[r for r in rows if r['split']=='val']
    audit(train+val,root,verify=True)
    if c['rebalance']:
        from rebalance import training_draws
        if not any(r['source']=='raabin' for r in train):
            raise ValueError('Rebalancing requires source ID raabin')
        train=training_draws(train,c['seed'])
    c=dict(c,manifest_sha256=manifest_hash,classes=list(CLASSES),
           class_weights=weights(train).tolist() if len(CLASSES)==5 else None,
           python=platform.python_version(),packages={k:version(k) for k in ('torch','torchvision','timm','safetensors')},
           device=str(device),training_draws=len(train))
    model=build(c['model'],c['pretrained'],c['variant']).to(device)
    tune_depth(model,c['depth'])
    if c['variant'] in ('frozen-dino','frozen-swin','dino-only'):
        idx=1 if c['variant']=='frozen-dino' else 0
        model.branches[idx].requires_grad_(False)
    loss_fn=nn.CrossEntropyLoss(weight=None if c['class_weights'] is None else
                                torch.tensor(c['class_weights'],device=device),label_smoothing=c['smoothing'])
    params=[p for p in model.parameters() if p.requires_grad]
    opt=(torch.optim.AdamW(params,lr=c['lr'],weight_decay=c['decay']) if c['optimizer']=='adamw' else
         torch.optim.SGD(params,lr=c['lr'],weight_decay=c['decay'],momentum=.9))
    sched=scheduler_for(opt,c)
    mixed=device.type=='cuda'
    scaler=torch.cuda.amp.GradScaler(enabled=mixed)
    train_batches=loader(train,root,c,True)
    val_batches=loader(val,root,c,False)
    folder.mkdir(parents=True,exist_ok=False)
    dump(folder/'config.json',c)
    best=-1.
    history=[]
    for epoch in range(1,c['epochs']+1):
        model.train()
        frozen_eval(model)
        total=correct=0
        numerator=mass_sum=0.
        lr=opt.param_groups[0]['lr']
        for x,y,_ in train_batches:
            x,y=x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=mixed):
                logits=model(x)
                loss=loss_fn(logits,y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            m=len(y) if loss_fn.weight is None else loss_fn.weight[y].sum().item()
            numerator+=loss.item()*m
            mass_sum+=m
            total+=len(y)
            correct+=int((logits.argmax(1)==y).sum().item())
        result=evaluate(model,val_batches,device,loss_fn)
        scores=result[0]
        acc=scores['accuracy']
        sched.step(acc) if c['schedule']=='plateau' else sched.step()
        history.append(dict(epoch=epoch,lr=lr,train_loss=numerator/mass_sum,train_accuracy=correct/total,
                            val_loss=scores['loss'],val_accuracy=acc,val_macro_f1=scores['macro_f1']))
        dump(folder/'history.json',history)
        if acc>best:
            best=acc
            best_epoch=epoch
            tmp=folder/'pending.safetensors'
            save_file({k:v.detach().contiguous().cpu() for k,v in model.state_dict().items()},str(tmp))
            os.replace(tmp,folder/'best.safetensors')
            best_result=result
    store_eval(folder/'validation',best_result)
    dump(folder/'complete.json',dict(epoch=best_epoch,validation_accuracy=best,
         checkpoint_sha256=digest(folder/'best.safetensors'),config_sha256=digest(folder/'config.json')))
    return best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train','validate','test'])
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu',choices=['cpu','cuda'])
    p.add_argument('--model',choices=(*MODELS,'smoke'),default='proposed')
    p.add_argument('--variant',choices=VARIANTS,default='text')
    p.add_argument('--condition',choices=CONDITIONS,default=CONDITIONS[-1])
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch',type=int)
    p.add_argument('--lr',type=float)
    p.add_argument('--decay',type=float)
    p.add_argument('--optimizer',choices=['sgd','adamw'])
    p.add_argument('--depth',choices=['full','last','head'])
    p.add_argument('--schedule',choices=['cosine','step','plateau'],default='cosine')
    p.add_argument('--smoothing',type=float,choices=[0.,.05,.10],default=0.)
    p.add_argument('--random-init',action='store_true')
    p.add_argument('--rebalance',action='store_true')
    a=p.parse_args()
    rows=load(a.manifest)
    audit(rows,split=True)
    device=torch.device(a.device)
    h=digest(a.manifest)
    if a.action=='train':
        fit(rows,a.root,a.run,options(a),device,h)
        return
    lock=json.loads((a.run/'complete.json').read_text())
    c=json.loads((a.run/'config.json').read_text())
    if (c['manifest_sha256']!=h or lock['checkpoint_sha256']!=digest(a.run/'best.safetensors') or
        lock['config_sha256']!=digest(a.run/'config.json') or c['classes']!=list(CLASSES)):
        raise ValueError('Manifest, model configuration or checkpoint changed')
    model=build(c['model'],False,c['variant']).to(device)
    model.load_state_dict(load_file(str(a.run/'best.safetensors')))
    part=[r for r in rows if r['split']==('test' if a.action=='test' else 'val')]
    audit(part,a.root,verify=True)
    cw=None if c['class_weights'] is None else torch.tensor(c['class_weights'],device=device)
    obj=nn.CrossEntropyLoss(weight=cw,label_smoothing=c['smoothing'])
    store_eval(a.run/a.action,evaluate(model,loader(part,a.root,c,False),device,obj))


if __name__=='__main__':
    main()
