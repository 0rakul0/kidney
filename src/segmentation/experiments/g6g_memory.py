"""G6g: continuous global anatomical memory for the frozen G3b-F8 MoE."""
import torch
from torch import nn
from torch.nn import functional as F
from .cooperative_moe import CooperativeAdapter, capture, pool, pooled, pose

VARIANTS = ('G6g_none', 'G6g_mean', 'G6g_individual')
FEATURES = ('cec_eccentricity', 'cec_mean_depth')
CONTEXT_DIM = 4


class ContinuousMemory(CooperativeAdapter):
    """G6d-like control, with an explicit descriptor token shared by all peers.

    All arms have identical trainable parameters and zero-initialized residuals.
    No hard spatial rule, no replacement of the original k3 atlas or router.
    """
    def __init__(self):
        super().__init__('G6d')
        self.anatomy = nn.Sequential(nn.Linear(CONTEXT_DIM,32,bias=False), nn.GELU(),
                                     nn.Linear(32,32,bias=False))

    def forward(self,z,fused,experts,gates,x,guide,descriptor):
        h,w=x.shape[-2:]
        if h%8 or w%8 or guide.shape!=(len(x),7,h,w):
            raise ValueError('Expected aligned native grid')
        if descriptor.shape!=(len(x),CONTEXT_DIM) or not torch.isfinite(descriptor).all():
            raise ValueError('Expected four finite anatomy values per image')
        if (descriptor<0).any():
            raise ValueError('Negative anatomical descriptor')
        k=(x[:,2:3]>.5).float()
        g=guide.float().clamp(0,1)*k
        support=g[:,4:5]
        spatial=torch.cat((x.float()*k,g[:,:4]*support,g[:,4:],pose(k)),1)
        occ=pool(k)
        context=self.context(torch.cat((fused.float(),pool(spatial)),1))
        regions=pool(g[:,:4]*support)
        tokens=[pooled(context,occ)]+[pooled(context,regions[:,i:i+1]) for i in range(4)]
        token=self.anatomy(descriptor.float()*4.)
        memory=self.memory(torch.cat(tokens,1))+token[:,:,None,None]
        memory=memory.expand(-1,-1,*context.shape[-2:])
        local=torch.stack([branch(torch.cat((context,memory,experts[:,i].float(),gates[:,i:i+1].float()),1))
                           for i,branch in enumerate(self.specialists)],1)
        message,a,ag=self.peer(local,experts[:,:,4].float(),occ)
        local=local+message
        delta=2*torch.stack([head(local[:,i]) for i,head in enumerate(self.heads)],1).tanh()
        def up(t):
            return F.interpolate(t,size=(h,w),mode='bilinear',align_corners=False)
        correction=up((gates[:,:,None]*delta[:,:,:4]).sum(1))*k
        binary=up(experts[:,:,4].float()+delta[:,:,4]*occ)
        return z.float()+correction, dict(binary=binary,delta=correction,gates=gates,
            peer_local=a,peer_global=ag,anatomy_token=token)


class ContinuousFamily(nn.Module):
    def __init__(self,base,variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant=variant
        self.base=base.requires_grad_(False).eval()
        self.adapter=ContinuousMemory()

    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self,x,sizes=None,return_aux=False,*,guide,descriptor):
        z,fused,experts,gates=capture(self.base,x,sizes,guide)
        z,aux=self.adapter(z,fused,experts,gates,x,guide,descriptor)
        return (z,aux) if return_aux else z
