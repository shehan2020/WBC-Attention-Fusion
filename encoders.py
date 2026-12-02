import timm
import torch
from torch import nn
from torchvision import models as tv


class Encoder(nn.Module):
    def __init__(self, kind, pretrained):
        super().__init__()
        self.kind = kind
        weights = 'DEFAULT' if pretrained else None
        if kind == 'dinov2':
            self.net = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=pretrained,
                                         img_size=224, num_classes=0, global_pool='token')
            self.dim = self.net.num_features
        elif kind in ('swinv2','swin'):
            make = tv.swin_v2_b if kind=='swinv2' else tv.swin_b
            self.net = make(weights=weights)
            self.dim = self.net.head.in_features
            self.net.head = nn.Identity()
        elif kind == 'mobilenetv3':
            net = tv.mobilenet_v3_large(weights=weights)
            self.dim = net.classifier[0].in_features
            self.net = nn.Sequential(net.features,net.avgpool,nn.Flatten())
        elif kind == 'densenet121':
            net = tv.densenet121(weights=weights)
            self.dim = net.classifier.in_features
            net.classifier = nn.Identity()
            self.net = net
        elif kind == 'vgg16':
            self.net = tv.vgg16(weights=weights)
            self.dim = self.net.classifier[-1].in_features
            self.net.classifier[-1] = nn.Identity()
        elif kind in ('convnextv2','coatnet0'):
            name = {'convnextv2':'convnextv2_base.fcmae_ft_in22k_in1k','coatnet0':'coatnet_0_rw_224.sw_in1k'}[kind]
            self.net = timm.create_model(name,pretrained=pretrained,num_classes=0)
            self.dim = self.net.num_features
        elif kind == 'nasnetmobile':
            from pytorchcv.model_provider import get_model
            self.net = get_model('nasnet_4a1056',pretrained=pretrained)
            tail = [m for m in self.net.output.modules() if isinstance(m,nn.Linear)]
            if len(tail)!=1:
                raise RuntimeError('Unexpected NASNet classifier layout')
            self.dim = tail[0].in_features
            self.net.output = nn.Identity()
        else:
            raise ValueError(kind)

    def last_block(self):
        n = self.net
        if self.kind=='dinov2':
            return n.blocks[-1]
        if self.kind in ('swin','swinv2'):
            return n.features[-1][-1]
        if self.kind=='mobilenetv3':
            return n[0][-1]
        if self.kind=='densenet121':
            return n.features.denseblock4
        if self.kind=='vgg16':
            return n.classifier
        if self.kind=='nasnetmobile':
            return list(n.features.stage3.children())[-1]
        return n.stages[-1]

    def forward(self,x):
        return self.net(x)


class Single(nn.Module):
    def __init__(self, branch, n):
        super().__init__()
        self.branches=nn.ModuleList([branch])
        self.classifier=nn.Linear(branch.dim,n)

    def forward(self,x):
        return self.classifier(self.branches[0](x))


class Smoke(nn.Sequential):
    def __init__(self,n):
        super().__init__(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3,n))


def tune_depth(model, depth):
    for branch in getattr(model,'branches',[]):
        branch.requires_grad_(depth=='full')
        if depth=='last':
            branch.last_block().requires_grad_(True)


def frozen_eval(model):
    # Prevent running-stat updates and dropout in frozen feature extractors.
    for branch in getattr(model,'branches',[]):
        if not all(p.requires_grad for p in branch.parameters()):
            branch.eval()
            if any(p.requires_grad for p in branch.parameters()):
                branch.last_block().train()
