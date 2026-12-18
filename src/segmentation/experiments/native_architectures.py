"""Native multiscale ablations. E1 widens the baseline while preserving its function."""
import torch
from torch import nn
from .train_unet import UNet


def expand_index(old,new,blocks=1):
    assert old%blocks==new%blocks==0 and old<=new
    return torch.cat([torch.arange(new//blocks)%(old//blocks)+j*(old//blocks) for j in range(blocks)])


@torch.no_grad()
def widen(source):
    """Duplicate features, splitting outgoing weights 45:55 to break symmetry."""
    target=UNet(3,4,48)
    original=dict(source.named_modules())
    for name,m in target.named_modules():
        if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d)):
            old=original[name]
            cat=name.startswith('conv') and name.endswith('.conv.0')
            ii=expand_index(old.in_channels,m.in_channels,2 if cat else 1)
            io=expand_index(old.out_channels,m.out_channels)
            weights=old.weight.transpose(0,1) if isinstance(m,nn.ConvTranspose2d) else old.weight
            n=torch.bincount(ii)[ii]
            duplicate=torch.arange(len(ii))%(len(ii)//(2 if cat else 1))>=old.in_channels//(2 if cat else 1)
            factor=torch.where(n==1,1.,torch.where(duplicate,.45,.55))
            w=weights[io][:,ii]*factor[None,:,None,None]
            m.weight.copy_(w.transpose(0,1) if isinstance(m,nn.ConvTranspose2d) else w)
            m.bias.copy_(old.bias[io])
        elif isinstance(m,nn.BatchNorm2d):
            old=original[name]
            idx=expand_index(old.num_features,m.num_features)
            for key in ('weight','bias','running_mean','running_var'):
                getattr(m,key).copy_(getattr(old,key)[idx])
            m.num_batches_tracked.copy_(old.num_batches_tracked)
    return target


def build(arm,base):
    if arm==0:
        return base
    core=widen(base)
    if arm==1:
        return core
    from .scale_experts import MultiScale
    return MultiScale(core,arm)
