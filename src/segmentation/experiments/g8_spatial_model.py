"""Spatial refinement ablation: identical four-expert head at 1/8, 1/4, 1/2 or native grid."""
import torch
from torch import nn
from torch.nn import functional as F
from .g8_adaptive_model import G8AdaptiveFamily
from .cooperative_moe import block,zero_head
from .g7_wide_model import WidePeerAttention
from .g7_perception_extended import perception_maps

GRIDS={"G8e0":8,"G8e1":4,"G8e2":2,"G8e3":1}

class SpatialRefinement(nn.Module):
    def __init__(self,stride):
        super().__init__()
        if stride not in (1,2,4,8):
            raise ValueError("Unsupported refinement grid")
        self.stride=stride
        # 16 perception + 3 image + 7 guide + 4 logits + 4 binary + 4 gates
        self.context=nn.Sequential(block(38,32),block(32,32))
        self.experts=nn.ModuleList(nn.Sequential(block(34,16),block(16,16)) for _ in range(4))
        self.peer=WidePeerAttention(16)
        self.heads=nn.ModuleList(zero_head(16,5) for _ in range(4))

    def forward(self,x,z,aux,guide,sizes):
        b,_,h,w=x.shape
        k=torch.zeros_like(x[:,2:3])
        maps=x.new_zeros((b,16,h,w),dtype=torch.float32)
        for j,(hh,ww) in enumerate(sizes):
            k[j,:,:hh,:ww]=(x[j,2:3,:hh,:ww]>.5)
            maps[j:j+1,:,:hh,:ww]=perception_maps(x[j:j+1,:,:hh,:ww],16)
        # Native evidence is available independently of the coarse expert grid.
        gates=F.interpolate(aux["gates"],size=(h+(-h%8),w+(-w%8)),mode="bilinear",align_corners=False)[...,:h,:w]
        inputs=torch.cat((maps,x.float()*k,guide.float()*k,z.float().softmax(1)*k,
                          aux["binary"].float().sigmoid()*k,gates*k),1)
        s=self.stride
        pad=(0,-w%s,0,-h%s)
        def down(a):
            return F.avg_pool2d(F.pad(a,pad),s,s) if s>1 else a
        occ=down(k)
        shared=self.context(down(inputs))
        route=down(gates*k)/occ.clamp_min(1e-7)
        evidence=down(aux["binary"].float()*k)/occ.clamp_min(1e-7)
        local=torch.stack([branch(torch.cat((shared,route[:,i:i+1],evidence[:,i:i+1]),1))
                           for i,branch in enumerate(self.experts)],1)
        msg,_,_=self.peer(local,evidence,occ)
        delta=2*torch.stack([head((local+msg)[:,i]) for i,head in enumerate(self.heads)],1).tanh()
        def up(a):
            return F.interpolate(a,size=(h+pad[3],w+pad[1]),mode="bilinear",align_corners=False)[...,:h,:w]
        correction=up((route[:,:,None]*delta[:,:,:4]).sum(1))*k
        binary=up(delta[:,:,4]*occ)*k
        return correction,binary

class G8SpatialFamily(G8AdaptiveFamily):
    def __init__(self,base,arm):
        super().__init__(base,"G8c1")
        self.spatial_arm=arm
        self.refinement=SpatialRefinement(GRIDS[arm])

    def forward(self,x,sizes=None,return_aux=False,*,guide,descriptor=None):
        sizes=sizes or [tuple(x.shape[-2:])]*len(x)
        z,aux=super().forward(x,sizes,return_aux=True,guide=guide)
        correction,binary=self.refinement(x,z,aux,guide,sizes)
        z=z+correction
        aux=dict(aux,binary=aux["binary"]+binary,
                 delta=aux["delta"]+correction,
                 refinement_delta=correction)
        return (z,aux) if return_aux else z
