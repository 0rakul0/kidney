"""Partial anatomical targets for a possible shared cortex/medulla annotation bias.

Codes are sets of allowed semantic classes (bit 1<<class), not new tissue IDs.
A3 is preserved. Legacy medulla is not assumed to be true medulla OR cortex.
"""
import numpy as np
import torch

BACKGROUND=1
CORTEX=2
MEDULLA=4
CEC=8
PARENCHYMA=CORTEX|MEDULLA
UNKNOWN=0
VERSION="g10_partial_anatomy_v1"

def partial_targets(a,ca,b,cb,paired,*,legacy_medulla_ambiguous=True):
    a,b=np.asarray(a),np.asarray(b)
    ca,cb=np.asarray(ca,bool),np.asarray(cb,bool)
    if a.ndim!=2 or not(a.shape==b.shape==ca.shape==cb.shape):
        raise ValueError("Reader geometry mismatch")
    if not np.isin(a,(0,1,2,3)).all() or not np.isin(b,(0,1,2,3)).all():
        raise ValueError("Invalid semantic labels")
    if np.any((a>0)&~ca) or np.any((b>0)&~cb):
        raise ValueError("Reader labels outside capsule")
    out=np.zeros(a.shape,np.uint8)
    if not paired:
        # Single-reader evidence is retained separately, never called A3.
        out[~ca]=BACKGROUND
        out[ca&(a==1)]=CORTEX
        out[ca&(a==2)]=PARENCHYMA if legacy_medulla_ambiguous else MEDULLA
        out[ca&(a==3)]=CEC
        return out
    out[~(ca|cb)]=BACKGROUND
    shared=ca&cb
    out[shared&(a==1)&(b==1)]=CORTEX
    out[shared&(a==3)&(b==3)]=CEC
    out[shared&(a==2)&(b==2)]=PARENCHYMA if legacy_medulla_ambiguous else MEDULLA
    out[shared&(((a==1)&(b==2))|((a==2)&(b==1)))]=PARENCHYMA
    # Unlabeled tissue, capsule disagreement, and CEC-vs-parenchyma
    # disagreement are unknown, not negative examples.
    return out

def partial_nll(logits,allowed,valid=None,weights=None):
    """-log sum of probability over the allowed set. Unknown is ignored.

    The caller must also mask or replace all conventional Dice, expert,
    edge, atlas and routing supervision that conflicts with allowed sets.
    This loss alone does not identify the latent cortex/medulla split.
    """
    if logits.ndim!=4 or logits.shape[1]!=4 or allowed.shape!=(logits.shape[0],*logits.shape[-2:]):
        raise ValueError("Target geometry mismatch")
    if allowed.dtype==torch.bool or allowed.is_floating_point():
        raise ValueError("Allowed sets must be integer bit masks")
    allowed=allowed.to(device=logits.device,dtype=torch.long)
    known=(allowed==BACKGROUND)|(allowed==CORTEX)|(allowed==MEDULLA)|(allowed==CEC)|(allowed==PARENCHYMA)|(allowed==UNKNOWN)
    if not known.all():
        raise ValueError("Unsupported allowed set")
    use=allowed!=UNKNOWN
    if valid is not None:
        if valid.shape!=allowed.shape:
            raise ValueError("Validity geometry mismatch")
        use=use&valid.to(device=logits.device,dtype=torch.bool)
    bits=torch.arange(4,device=logits.device,dtype=torch.long)
    permitted=(allowed[:,None]&(1<<bits[None,:,None,None]))!=0
    # Avoid all -inf on ignored pixels; replace with the full class set.
    permitted=permitted|~use[:,None]
    lp=logits.float().log_softmax(1)
    loss=-torch.logsumexp(lp.masked_fill(~permitted,float("-inf")),dim=1)
    w=use.float()
    if weights is not None:
        if weights.shape!=allowed.shape or not torch.isfinite(weights).all() or (weights<0).any():
            raise ValueError("Invalid confidence weights")
        w=w*weights.to(device=logits.device,dtype=torch.float32)
    return (loss*w).sum()/w.sum().clamp_min(1.)

def review_override(allowed,review):
    """Apply explicitly reviewed pixels only, never use geometry as a true label.

    review values: 0 unchanged, 1 cortex confirmed, 2 pyramid confirmed,
    3 parenchyma unresolved, 255 unknown. Other values are rejected.
    A review cannot change CEC/background or invent renal support.
    """
    allowed,review=np.asarray(allowed),np.asarray(review)
    if allowed.shape!=review.shape or not np.isin(review,(0,1,2,3,255)).all():
        raise ValueError("Invalid review")
    change=review!=0
    if np.any(change&~np.isin(allowed,(CORTEX,MEDULLA,PARENCHYMA))):
        raise ValueError("Review outside labeled parenchyma")
    out=allowed.copy()
    for r,c in ((1,CORTEX),(2,MEDULLA),(3,PARENCHYMA),(255,UNKNOWN)):
        out[review==r]=c
    return out
