"""G6c/d/e: bounded, cooperative adapters for frozen G3b specialists."""
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ("G6c", "G6d", "G6e")


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.GELU())


def zero_head(cin, cout):
    layer = nn.Conv2d(cin, cout, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def pose(mask):
    """Unsigned PCA coordinates and anisotropy; no claim of 3D pose."""
    k = mask.float()
    h, w = k.shape[-2:]
    yy = torch.arange(h, device=k.device, dtype=k.dtype)[None, None, :, None]
    xx = torch.arange(w, device=k.device, dtype=k.dtype)[None, None, None, :]
    n = k.sum((-2, -1), keepdim=True).clamp_min(1)
    x = xx - (k * xx).sum((-2, -1), keepdim=True) / n
    y = yy - (k * yy).sum((-2, -1), keepdim=True) / n
    a = (k * x.square()).sum((-2, -1), keepdim=True) / n
    b = (k * y.square()).sum((-2, -1), keepdim=True) / n
    c = (k * x * y).sum((-2, -1), keepdim=True) / n
    gap = ((a-b).square()+4*c.square()).sqrt()
    angle = .5 * torch.atan2(2*c, a-b)
    u = x*angle.cos()+y*angle.sin()
    v = -x*angle.sin()+y*angle.cos()
    major = ((a+b+gap)*.5).clamp_min(1).sqrt()
    minor = ((a+b-gap)*.5).clamp_min(1).sqrt()
    reliability = (gap/(a+b).clamp_min(1)).clamp(0, 1)
    return torch.cat(((u.abs()/(3*major)).clamp(0,1)*reliability,
                      (v.abs()/(3*minor)).clamp(0,1)*reliability,
                      reliability.expand_as(k)), 1)*k


def pool(t):
    return F.avg_pool2d(t, 8, 8)


def pooled(t, w):
    return (t*w).sum((-2,-1), keepdim=True)/w.sum((-2,-1), keepdim=True).clamp_min(1e-6)


def capture(base, x, sizes, guide):
    """Capture exactly the frozen G3b visual and specialist evidence. No persistent hooks."""
    enc = base.base.encoder
    seen = {}
    def before(_module, args):
        seen['fused'] = args[0].detach()
    def record(i):
        def hook(_module, _args, out):
            seen[i] = out.detach()
        return hook
    handles = [enc.router.register_forward_pre_hook(before)]
    handles += [branch.register_forward_hook(record(i)) for i,branch in enumerate(enc.experts)]
    try:
        with torch.no_grad():
            base.eval()
            z, aux = base(x, sizes, guide=guide, return_aux=True)
    finally:
        for handle in handles:
            handle.remove()
    return z.detach(), seen['fused'], torch.stack([seen[i] for i in range(4)], 1), aux['gates'].detach()


class PeerAttention(nn.Module):
    """At every cell, consult the other experts locally and through global evidence tokens."""
    def __init__(self):
        super().__init__()
        self.q = nn.Conv2d(32, 16, 1)
        self.k = nn.Conv2d(32, 16, 1)
        self.v = nn.Conv2d(32, 32, 1)
        self.out = nn.Conv2d(32, 32, 1)

    def forward(self, local, evidence, occupancy):
        b,e,_,h,w = local.shape
        def project(layer):
            return layer(local.flatten(0,1)).reshape(b,e,-1,h,w)
        q,k,v = project(self.q),project(self.k),project(self.v)
        weight = evidence.sigmoid().unsqueeze(2)*occupancy[:,None]
        kg = pooled(k,weight)[...,0,0]
        vg = pooled(v,weight)[...,0,0]
        diag = torch.eye(e, device=local.device, dtype=torch.bool)[None,:,:,None,None]
        local_scores = torch.einsum('bechw,bfchw->befhw', q,k)/4
        global_scores = torch.einsum('bechw,bfc->befhw', q,kg)/4
        a = local_scores.masked_fill(diag,float('-inf')).softmax(2)
        ag = global_scores.masked_fill(diag,float('-inf')).softmax(2)
        message = .5*(torch.einsum('befhw,bfchw->bechw',a,v)+torch.einsum('befhw,bfc->bechw',ag,vg))
        message = self.out(message.flatten(0,1)).reshape_as(local)
        return message, a, ag


class CooperativeAdapter(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.context = nn.Sequential(block(128+13,32),block(32,32))
        self.memory = nn.Sequential(nn.Conv2d(5*32,32,1),nn.GELU())
        self.specialists = nn.ModuleList(block(32+32+5+1,32) for _ in range(4))
        self.heads = nn.ModuleList(zero_head(32,5) for _ in range(4))
        self.peer = PeerAttention() if variant!='G6c' else None
        self.refine = nn.Sequential(block(22,16),block(16,16),zero_head(16,4)) if variant=='G6e' else None

    def forward(self, z, fused, experts, gates, x, guide):
        h,w = x.shape[-2:]
        if h%8 or w%8 or guide.shape != (len(x),7,h,w):
            raise ValueError('Expected aligned padded native grid')
        k = (x[:,2:3]>.5).float()
        g = guide.float().clamp(0,1)*k
        support = g[:,4:5]
        spatial = torch.cat((x.float()*k,g[:,:4]*support,g[:,4:],pose(k)),1)
        occ = pool(k)
        context = self.context(torch.cat((fused.float(),pool(spatial)),1))
        # Shared anatomical memory contains all four atlas-region tokens plus a global visual token.
        regions = pool(g[:,:4]*support)
        memory = self.memory(torch.cat([pooled(context,occ)]+[pooled(context,regions[:,i:i+1]) for i in range(4)],1))
        memory = memory.expand(-1,-1,*context.shape[-2:])
        local = torch.stack([branch(torch.cat((context,memory,experts[:,i].float(),gates[:,i:i+1].float()),1))
                             for i,branch in enumerate(self.specialists)],1)
        aux = {}
        if self.peer is not None:
            message,a,ag = self.peer(local,experts[:,:,4].float(),occ)
            local = local+message
            aux['peer_local'] = a
            aux['peer_global'] = ag
        delta = 2*torch.stack([head(local[:,i]) for i,head in enumerate(self.heads)],1).tanh()
        def up(t):
            return F.interpolate(t,size=(h,w),mode='bilinear',align_corners=False)
        correction = up((gates[:,:,None]*delta[:,:,:4]).sum(1))*k
        current = z.float()+correction
        binary = up(experts[:,:,4].float()+delta[:,:,4]*occ)
        if self.refine is not None:
            p = current.softmax(1)
            entropy = -(p*p.clamp_min(1e-8).log()).sum(1,keepdim=True)/1.38629436112
            correction = correction+self.refine(torch.cat((spatial,p,binary.sigmoid(),entropy),1)).tanh()*(.25+.75*entropy)*k
            current = z.float()+correction
        aux.update(binary=binary,delta=correction,gates=gates)
        return current,aux


class CooperativeFamily(nn.Module):
    """Frozen G3b backbone plus trainable adapter; same explicit guide API."""
    context = True

    def __init__(self, base, variant):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.variant = variant
        self.adapter = CooperativeAdapter(variant)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, x, sizes=None, return_aux=False, *, guide=None):
        z, fused, experts, gates = capture(self.base,x,sizes,guide)
        z, aux = self.adapter(z,fused,experts,gates,x,guide)
        return (z,aux) if return_aux else z
