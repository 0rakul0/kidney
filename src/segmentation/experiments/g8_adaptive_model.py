"""G8c: keep G7f adapter identical, but permit gradient flow into selected G3b modules."""
import torch
from torch import nn
from torch.nn import functional as F
from .g7_wide_model import G7WideFamily
from .cooperative_moe import pool, pooled, pose
from .g7_perception_extended import perception_maps

ARMS={
    "G8c1":("router",),
    "G8c2":("experts",),
    "G8c3":("views.0.stages.3","views.1.stages.3","swin.layers.3"),
    "G8c4":("router","experts","views.0.stages.3","views.1.stages.3","swin.layers.3"),
}
ADAPTER_LR=3e-4
BACKBONE_LR=3e-5

def capture_trainable(base,x,sizes,guide):
    """Same G3b forward as before, but no detach/no_grad around trainable graph."""
    enc=base.base.encoder
    seen={}
    def before(_module,args):
        seen["fused"]=args[0]
    def record(i):
        def hook(_module,_args,out):
            seen[i]=out
        return hook
    handles=[enc.router.register_forward_pre_hook(before)]
    handles += [branch.register_forward_hook(record(i)) for i,branch in enumerate(enc.experts)]
    try:
        z,aux=base(x,sizes,guide=guide,return_aux=True)
    finally:
        for handle in handles:
            handle.remove()
    return z,seen["fused"],torch.stack([seen[i] for i in range(4)],1),aux["gates"]

class G8AdaptiveFamily(G7WideFamily):
    def __init__(self,base,arm):
        super().__init__(base,64,16)
        if arm not in ARMS:
            raise ValueError("Unknown G8c arm")
        self.arm=arm
        enc=self.base.base.encoder
        # Exact stage names, fail loudly if the timm layout differs.
        for name in ARMS[arm]:
            module=enc.get_submodule(name)
            if not any(True for _ in module.parameters()):
                raise ValueError("Empty trainable module: "+name)
            module.requires_grad_(True)

    def optimizer_groups(self):
        groups=[dict(params=[p for n,p in self.named_parameters() if p.requires_grad and not n.startswith("base.")],
                     lr=ADAPTER_LR,name="adapter")]
        for name in ARMS[self.arm]:
            module=self.base.base.encoder.get_submodule(name)
            groups.append(dict(params=list(module.parameters()),lr=BACKBONE_LR,name=name))
        ids=[id(p) for group in groups for p in group["params"]]
        if len(ids)!=len(set(ids)) or set(ids)!={id(p) for p in self.parameters() if p.requires_grad}:
            raise ValueError("Optimizer coverage mismatch")
        return groups

    def train(self,mode=True):
        # Eval mode does NOT disable gradients. Keep the pretrained backbone's
        # stochastic layers and running statistics fixed in all arms.
        super().train(mode)
        return self

    def checkpoint_keys(self):
        trainable={n for n,p in self.named_parameters() if p.requires_grad}
        return {k for k in self.state_dict() if not k.startswith("base.") or k in trainable}

    def trainable_state(self):
        keys=self.checkpoint_keys()
        return {k:v.detach().cpu().clone() for k,v in self.state_dict().items() if k in keys}

    def restore_trainable(self,state):
        if state.keys()!=self.checkpoint_keys():
            raise ValueError("Trainable checkpoint keys mismatch")
        self.load_state_dict(state,strict=False)

    def forward(self, x, sizes=None, return_aux=False, *, guide, descriptor=None):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected Bx3xHxW legacy input")
        b, _, h, w = x.shape
        sizes = sizes or [(h, w)] * b
        if len(sizes) != b or any(not (0 < a <= h and 0 < c <= w) for a,c in sizes):
            raise ValueError("Invalid native sizes")
        if guide.shape != (b, 7, h, w) or not torch.isfinite(guide).all():
            raise ValueError("Expected finite seven-plane atlas")
        pad = (0, -w % 8, 0, -h % 8)
        x = F.pad(x, pad)
        guide = F.pad(guide.to(x.device, torch.float32), pad)
        k = torch.zeros_like(x[:, 2:3])
        for j, (a, c) in enumerate(sizes):
            k[j, :, :a, :c] = (x[j, 2:3, :a, :c] > .5)
        g = guide.clamp(0, 1) * k
        # Generate maps on each actual crop, never on batch padding.
        planes = x.new_zeros((b, self.channels, *x.shape[-2:]), dtype=torch.float32)
        for j, (a, c) in enumerate(sizes):
            planes[j:j+1, :, :a, :c] = perception_maps(x[j:j+1, :, :a, :c], self.channels)
        z, fused, experts, gates = capture_trainable(self.base, x, sizes, g)
        occ = pool(k)
        support = g[:, 4:5]
        spatial = torch.cat((g[:, :4]*support, g[:, 4:], pose(k)), 1)
        features = self.context_net(torch.cat((fused.float(), self.perceptual(planes), pool(spatial)), 1))
        regions = pool(g[:, :4]*support)
        tokens = self.tokens(torch.cat([pooled(features, occ)] +
            [pooled(features, regions[:, i:i+1]) for i in range(4)], 1))
        tokens = tokens.expand_as(features)
        local = torch.stack([branch(torch.cat((features, tokens, experts[:, i].float(),
            gates[:, i:i+1].float()), 1)) for i, branch in enumerate(self.specialists)], 1)
        message, peer_local, peer_global = self.peer(local, experts[:, :, 4].float(), occ)
        local = local + message
        delta = 2 * torch.stack([head(local[:, i]) for i, head in enumerate(self.heads)], 1).tanh()
        def up(t):
            return F.interpolate(t, size=x.shape[-2:], mode="bilinear", align_corners=False)
        correction = up((gates[:, :, None] * delta[:, :, :4]).sum(1)) * k
        z = (z.float() + correction)[..., :h, :w]
        aux = dict(binary=up(experts[:, :, 4].float() + delta[:, :, 4]*occ)[..., :h, :w],
                   delta=correction[..., :h, :w], gates=gates, peer_local=peer_local,
                   peer_global=peer_global)
        return (z, aux) if return_aux else z
