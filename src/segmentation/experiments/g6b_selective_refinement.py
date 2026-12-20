"""G6b: conservative bidirectional cortical correction on the native grid."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .g6_cortical_recovery import peripheral_input, block

THRESHOLDS=(.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,.975)
DISABLED=1.1
AREA_LIMIT=.05


def prepare(image,capsule,fraction=.18):
    """Five channels, an exterior band and a separate interior band."""
    x,outer,crop,width=peripheral_input(image,capsule,fraction)
    k=np.asarray(capsule,bool)
    inner=np.zeros_like(outer)
    if width:
        depth=cv2.distanceTransform(np.pad(k.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
        inner=k[crop] & (depth[crop]<=width)
    x[4]=inner|outer
    return x,outer,inner,crop,width


def targets(readers,band,crop):
    """Separate cortex and definite exterior-of-manual-capsule soft targets.

    Unlabeled pixels inside a reader's capsule are unknown for cortex, but
    known for the exterior head. Reader eligibility is set before this call.
    """
    votes=np.zeros((2,*band.shape),np.float32)
    count=np.zeros_like(votes)
    for labels,cap in readers:
        a=np.asarray(labels)[crop]
        k=np.asarray(cap,bool)[crop]
        if a.shape!=band.shape or k.shape!=band.shape or not np.any(cap):
            raise ValueError("Invalid reader geometry")
        known=((a>0)|~k)&band
        votes[0]+=(a==1)&known
        count[0]+=known
        votes[1]+=(~k)&band
        count[1]+=band
    return np.divide(votes,count,out=np.zeros_like(votes),where=count>0),count>0


class Refiner(nn.Module):
    """Native-resolution dual-head network, initialized independently per fold."""
    def __init__(self):
        super().__init__()
        self.stem=block(5,24)
        self.body=nn.Sequential(block(24,32,2),block(32,32,4),block(32,32,2))
        self.head=nn.Sequential(block(56,24),nn.Conv2d(24,2,1))
    def forward(self,x):
        local=self.stem(x)
        return self.head(torch.cat((local,self.body(local)),1))


def loss_fn(logits,target,valid):
    """FP-sensitive Tversky/BCE and online mining of hard known negatives."""
    losses=[]
    for j in range(2):
        v=valid[:,j]
        if not v.any():
            continue
        z,t=logits[:,j][v].float(),target[:,j][v].float()
        p=z.sigmoid()
        bce=F.binary_cross_entropy_with_logits(z,t,reduction="none")
        tp=(p*t).sum()
        fp=(p*(1-t)).sum()
        fn=((1-p)*t).sum()
        tversky=1-(tp+1)/(tp+.7*fp+.3*fn+1)
        negative=bce[t<=.1]
        hard=negative.topk(max(1,int(.20*len(negative)))).values.mean() if len(negative) else z.sum()*0
        losses.append(tversky+(bce*(2-t)).mean()+.25*hard)
    return torch.stack(losses).mean() if losses else logits.sum()*0


def scores(prob):
    """Joint evidence scores, not calibrated pixel probabilities."""
    p=np.asarray(prob,np.float32)
    if p.ndim!=3 or p.shape[0]!=2 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Expected two finite probability planes")
    return np.minimum(p[0],1-p[1]),np.minimum(p[1],1-p[0])


def touching(candidate,anchor):
    """Keep connected candidate components adjacent to a specified anchor."""
    candidate=np.asarray(candidate,bool)
    if not candidate.any() or not anchor.any():
        return np.zeros_like(candidate)
    _,labels=cv2.connectedComponents(candidate.astype(np.uint8),connectivity=8)
    near=cv2.dilate(anchor.astype(np.uint8),np.ones((3,3),np.uint8))>0
    ids=np.unique(labels[candidate&near])
    return candidate & np.isin(labels,ids)


def filter_actions(base,k,outer,inner,add,remove,area_limit=AREA_LIMIT):
    """Preserve deep structures; limit each action and reject detached pieces."""
    k=np.asarray(k,bool)
    base=np.asarray(base)
    if any(np.shape(a)!=k.shape for a in (base,outer,inner,add,remove)):
        raise ValueError("Native band shape mismatch")
    if np.any(base[~k]) or not 0<area_limit<=.2:
        raise ValueError("Expected capsule-constrained baseline")
    limit=int(np.floor(area_limit*k.sum()))
    remove=touching(np.asarray(remove,bool)&inner&k&(base==1),~k)
    if remove.sum()>limit:
        remove[:]=False
    if remove.any():
        # No original kidney component may vanish or split.
        n,old=cv2.connectedComponents(k.astype(np.uint8),connectivity=8)
        _,new=cv2.connectedComponents((k&~remove).astype(np.uint8),connectivity=8)
        for j in range(1,n):
            ids=np.unique(new[(old==j)&~remove])
            if len(ids)!=1:
                remove[:]=False
                break
    # An expansion must touch retained predicted cortex, not just the kidney.
    add=touching(np.asarray(add,bool)&outer&~k,(base==1)&~remove)
    if add.sum()>limit:
        add[:]=False
    return add,remove


def candidates(prob,base,k,outer,inner,add_threshold,remove_threshold):
    a,r=scores(prob)
    return filter_actions(base,k,outer,inner,a>=add_threshold,r>=remove_threshold)


def calibrate(records,min_add=.65,min_remove=.85,min_pixels=100,min_exams=5):
    """Select from held-out training-fold predictions only.

    Each record has exam, prob, x/outer/inner, target, valid. The all-cortex
    capsule is a proxy for the eligible action region, NOT a trained F8 output.
    Unknown cortical votes are conservatively counted as non-confirmation.
    """
    rows=[]
    for action,minimum,head in (("add",min_add,0),("remove",min_remove,1)):
        for threshold in THRESHOLDS:
            selected=correct=known=0.
            exams=set()
            for z in records:
                k=z["x"][2]>.5
                a,r=candidates(z["prob"],k.astype(np.uint8),k,z["outer"],z["inner"],
                               threshold if head==0 else DISABLED,threshold if head==1 else DISABLED)
                mask=a if head==0 else r
                if mask.any():
                    exams.add(z["exam"])
                selected+=int(mask.sum())
                correct+=float((z["target"][head]*z["valid"][head]*mask).sum())
                known+=int((z["valid"][head]&mask).sum())
            precision=correct/max(1,selected)
            coverage=known/max(1,selected)
            eligible=(selected>=min_pixels and len(exams)>=min_exams and precision>=minimum and coverage>=.90)
            rows.append(dict(action=action,threshold=threshold,selected=int(selected),expected_correct=correct,
                             precision=precision,known_fraction=coverage,exams=len(exams),eligible=int(eligible)))
    thresholds={}
    for action in ("add","remove"):
        eligible=[r for r in rows if r["action"]==action and r["eligible"]]
        # Largest confirmed recovery among the conservative candidates; tie
        # break toward stricter thresholds. Abstain if none pass.
        thresholds[action]=max(eligible,key=lambda r:(r["expected_correct"],r["threshold"]))["threshold"] if eligible else DISABLED
    return thresholds,rows


def apply_ensemble(base,capsule,item,probabilities,thresholds,add_only=False):
    """Apply majority votes then re-check geometry on the real G3b prediction."""
    _,outer,inner,crop,_=item
    k=np.asarray(capsule,bool)
    if not probabilities or base.shape!=k.shape or np.any(base[~k]):
        raise ValueError("Invalid ensemble/baseline")
    if not k.any():
        return base.copy(),np.zeros_like(k),np.zeros_like(k)
    local=base[crop]
    kc=k[crop]
    adds,removes=[],[]
    for p in probabilities:
        a,r=candidates(p,local,kc,outer,inner,thresholds["add"],
                       DISABLED if add_only else thresholds["remove"])
        adds.append(a)
        removes.append(r)
    n=len(probabilities)//2+1
    a,r=filter_actions(local,kc,outer,inner,np.sum(adds,axis=0)>=n,np.sum(removes,axis=0)>=n)
    add=np.zeros_like(k); remove=np.zeros_like(k)
    add[crop],remove[crop]=a,r
    out=base.copy()
    out[remove]=0
    out[add]=1
    return out,add,remove
