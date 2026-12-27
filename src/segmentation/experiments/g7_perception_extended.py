"""Nested 9/16-plane device-native perception for capacity ablations."""
import torch
import torch.nn.functional as F
from .g7_perception_cuda import perception_maps as original_maps, CHANNELS as BASE_CHANNELS

CHANNELS=BASE_CHANNELS+("mean_5","mean_15","std_5","std_15",
                        "signed_residual_15","abs_laplacian","entropy_15")

@torch.no_grad()
def perception_maps(x,channels=16):
    if channels not in (9,16):
        raise ValueError("Expected 9 or 16 perceptual channels")
    base=original_maps(x)
    if channels==9:
        return base
    f=base[:,0:1]
    k=base[:,2:3]
    def avg(a,n):
        return F.avg_pool2d(a,n,1,n//2,count_include_pad=True)
    def stats(n):
        mass=avg(k,n).clamp_min(1e-8)
        mean=avg(f,n)/mass
        std=(avg(f.square(),n)/mass-mean.square()).clamp_min(0).sqrt()
        return mean,std,mass
    m5,s5,_=stats(5)
    m15,s15,mass=stats(15)
    residual=.5+.5*(f-m15)
    kernel=f.new_tensor([[0,1,0],[1,-4,1],[0,1,0]])[None,None]
    lap=F.conv2d(F.pad(f,(1,1,1,1),mode="replicate"),kernel).abs()/4
    entropy=torch.zeros_like(f)
    u=(f*255).round().long()
    for i in range(8):
        prob=avg(((u//32)==i).float()*k,15)/mass
        entropy-=prob*prob.clamp_min(1e-8).log2()/3
    extra=torch.cat((m5,m15,s5,s15,residual,lap,entropy),1).clamp(0,1)*k
    return torch.cat((base,extra),1)
