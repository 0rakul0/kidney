"""Confidence-weighted A1/A2 supervision. A3 remains the hard agreement reference."""
import numpy as np
import torch
import torch.nn.functional as F
from .a3_consensus import converge
from .scale_experts import edge_target

VERSION="g8_weighted_readers_v1"
DISAGREEMENT_WEIGHT=.5

def targets(a,ca,b,cb,kidney,crop):
    agreed,candidate,disputed,paired=converge(a,ca,b,cb)
    ca,cb,kidney=[np.asarray(k,dtype=bool) for k in (ca,cb,kidney)]
    if kidney.shape!=a.shape:
        raise ValueError("Predicted capsule shape mismatch")
    # Known background only outside both human capsules. A zero inside a
    # manual capsule is not proof of background or a valid tissue vote.
    left=np.zeros(a.shape,np.uint8)
    right=np.zeros_like(left)
    weights=np.zeros(a.shape,np.float32)
    weights[~candidate]=1
    known=(agreed>0)&kidney
    left[known]=right[known]=agreed[known]
    weights[known]=1
    soft=(a>0)&(b>0)&(a!=b)&ca&cb&kidney if paired else np.zeros_like(kidney)
    left[soft]=a[soft]
    right[soft]=b[soft]
    weights[soft]=DISAGREEMENT_WEIGHT
    left,right,weights=[v[crop].copy() for v in (left,right,weights)]
    stats=dict(paired=int(paired),reference="A3_weighted" if paired else "A1_fallback",
        strong_foreground=int(((weights==1)&(left>0)).sum()),
        soft_foreground=int((weights==DISAGREEMENT_WEIGHT).sum()),
        unknown_pixels=int((weights==0).sum()),roi_pixels=int(weights.size),
        disputed_pixels=int(disputed.sum()),candidate_pixels=int(candidate.sum()))
    for c in (1,2,3):
        stats[f"effective_class_{c}"]=float((weights*((left==c).astype(np.float32)+(right==c).astype(np.float32))*.5).sum(dtype=np.float64))
    return (left,right,weights),stats

def weighted_losses(z,aux,a,b,confidence,valid,cortex_weight=1.):
    if cortex_weight not in (1.,2.):
        raise ValueError("Unsupported cortical weight")
    if not (a.shape==b.shape==confidence.shape==valid.shape):
        raise ValueError("Target geometry mismatch")
    w=confidence.float()*valid.float()
    support=w>0
    w=w[:,None]
    ref=torch.stack([.5*((a==c).float()+(b==c).float()) for c in (1,2,3)],1)
    p=z.float().softmax(1)[:,1:]
    dims=(0,2,3)
    def dice(prob,truth,weight,smooth):
        return 1-(2*(prob*truth*weight).sum(dims)+smooth)/(((prob+truth)*weight).sum(dims)+smooth)
    cw=z.new_tensor([cortex_weight,1.,1.],dtype=torch.float32)
    seg=(dice(p,ref,w,1e-6)*cw).sum()/cw.sum()
    # Interface target averages each reader's boundary evidence. Exclude
    # neighborhoods containing unknown pixels; use the lowest local confidence.
    edge_ref=.5*(edge_target(a,support).amax(1,keepdim=True)+edge_target(b,support).amax(1,keepdim=True))
    edge_w=-F.max_pool2d(-w,3,1,1)
    target=torch.cat((ref,edge_ref),1)
    expert_w=torch.cat((w.expand(-1,3,-1,-1),edge_w),1)
    logits=aux["binary"].float()
    scores=dice(logits.sigmoid(),target,expert_w,1.)
    scores=scores+(F.binary_cross_entropy_with_logits(logits,target,reduction="none")*expert_w).sum(dims)/expert_w.sum(dims).clamp_min(1)
    ew=torch.cat((cw,cw.new_ones(1)))
    return seg,(scores*ew).sum()/ew.sum()
