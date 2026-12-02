import torch
from torch import nn
from encoders import Encoder, Single, Smoke

VARIANTS = ('text','figure')


class Fusion(nn.Module):
    def __init__(self, branches, variant='text'):
        super().__init__()
        self.branches=nn.ModuleList(branches)
        self.proj=nn.ModuleList(nn.Linear(m.dim,512) for m in branches)
        self.norm=nn.LayerNorm(512)
        self.attn=nn.MultiheadAttention(512,8,batch_first=True)
        width = 512 if variant=='text' else 256
        self.ff=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,512),nn.ReLU(),nn.Dropout(.25),
                              nn.Identity() if width==512 else nn.Linear(512,width))
        self.skip=nn.Identity() if width==512 else nn.Linear(512,width)
        hidden=8 if variant=='text' else 256
        self.head=nn.Sequential(nn.Dropout(.35),nn.Linear(width,hidden),nn.ReLU(),nn.Dropout(.45),nn.Linear(hidden,5))

    def forward(self,x):
        tokens=torch.stack([p(b(x)) for p,b in zip(self.proj,self.branches)],dim=1)
        q=self.norm(tokens)
        z=tokens+self.attn(q,q,q,need_weights=False)[0]
        return self.head((self.skip(z)+self.ff(z)).mean(1))


class ConcatBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(c,c,7,padding=3,groups=c),nn.BatchNorm2d(c),
                               nn.Conv2d(c,4*c,1),nn.ReLU(),nn.Conv2d(4*c,c,1))
    def forward(self,x):
        return x+self.net(x)


class ConcatNeXt(nn.Module):
    """CNN reconstruction from the ConcatNeXt architecture paper, Table 2."""
    def __init__(self):
        super().__init__()
        widths=(96,192,384,768)
        self.stem=nn.Conv2d(3,96,4,stride=4)
        self.stages=nn.ModuleList(nn.Sequential(ConcatBlock(c),ConcatBlock(c)) for c in widths)
        self.pool=nn.MaxPool2d(3,stride=2,padding=1)
        self.patch=nn.ModuleList(nn.Conv2d(c,2*c,k,stride=k) for c,k in zip(widths,(8,4,2)))
        self.fc=nn.Linear(2112,5)

    def forward(self,x):
        z=self.stem(x)
        maps=[]
        for i,stage in enumerate(self.stages):
            updated=stage(z)
            if i<3:
                maps.append(self.patch[i](updated))
                z=self.pool(torch.cat((z,updated),dim=1))
            else:
                maps.append(torch.relu(updated))
        return self.fc(torch.cat(maps,dim=1).mean((-2,-1)))


def build(name,pretrained,variant):
    if name=='smoke':
        return Smoke(5)
    if name=='concatnext':
        return ConcatNeXt()
    if name!='proposed':
        return Single(Encoder(name,pretrained),5)
    return Fusion([Encoder(k,pretrained) for k in ('dinov2','densenet121','mobilenetv3')],variant)
