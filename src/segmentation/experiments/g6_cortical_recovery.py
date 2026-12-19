"""G6: bounded, native-resolution cortical recovery outside the OOF capsule."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def peripheral_input(image,capsule,fraction=.18):
    """Only image and predicted capsule determine the ROI, ring and inputs."""
    k=np.asarray(capsule,bool)
    if image.shape!=k.shape or image.ndim!=2 or not 0<fraction<=.5:
        raise ValueError("Invalid image, capsule or ring fraction")
    if not k.any():
        # No recovery when the initial kidney localization has failed.
        return np.zeros((5,1,1),np.float32),np.zeros((1,1),bool),np.s_[:1,:1],0
    radius=np.sqrt(k.sum()/np.pi)
    width=int(np.clip(round(fraction*radius),4,32))
    outer=cv2.distanceTransform((~k).astype(np.uint8),cv2.DIST_L2,5)
    inner=cv2.distanceTransform(np.pad(k.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
    ring=(~k)&(outer<=width)
    # Preserve native coordinates and include context beyond the eligible band.
    yy,xx=np.where(k|ring)
    h,w=k.shape
    crop=np.s_[max(0,yy.min()-12):min(h,yy.max()+13),
               max(0,xx.min()-12):min(w,xx.max()+13)]
    raw=image[crop].astype(np.float32)/255.
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(image[crop])/255.
    signed=np.clip((inner-outer)/width,-1,1)
    planes=np.stack([raw,clahe,k[crop],signed[crop],ring[crop]]).astype(np.float32)
    return planes,ring[crop],crop,width


def supervision(readers,ring,crop):
    """Soft votes; unlabeled pixels inside a manual capsule are unknown."""
    count=np.zeros(ring.shape,np.float32)
    target=np.zeros_like(count)
    for labels,capsule in readers:
        a=np.asarray(labels)[crop]
        cap=np.asarray(capsule,bool)[crop]
        if not np.any(labels==1):
            continue
        known=((a>0)|~cap)&ring
        target+=(a==1)&known
        count+=known
    return np.divide(target,count,out=np.zeros_like(target),where=count>0),count>0


def block(a,b,dilation=1):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=dilation,dilation=dilation,bias=False),
                         nn.GroupNorm(8,b),nn.GELU())


class RecoveryNet(nn.Module):
    """A small full-resolution specialist; receptive field spans the band."""
    def __init__(self):
        super().__init__()
        self.stem=block(5,24)
        self.body=nn.Sequential(block(24,32,2),block(32,32,4),block(32,32,2))
        self.head=nn.Sequential(block(56,24),nn.Conv2d(24,1,1))
    def forward(self,x):
        local=self.stem(x)
        return self.head(torch.cat((local,self.body(local)),1))[:,0]


def recovery_loss(logits,target,valid):
    if not valid.any():
        return logits.sum()*0.
    z,t=logits.float()[valid],target.float()[valid]
    p=z.sigmoid()
    # Soft Dice + BCE. Weight each class using fixed, mild positive weighting.
    bce=F.binary_cross_entropy_with_logits(z,t,reduction="none")
    dice=1-(2*(p*t).sum()+1)/((p+t).sum()+1)
    return dice+(bce*(1+t)).mean()


def combine(base,capsule,prob,ring,crop,threshold=.5):
    """Only add cortical pixels in the ring connected to the predicted capsule."""
    k=np.asarray(capsule,bool)
    base=np.asarray(base,dtype=np.uint8)
    if base.shape!=k.shape or np.any(base[~k]) or prob.shape!=ring.shape:
        raise ValueError("Expected a capsule-constrained baseline and native ring")
    if not 0<threshold<1:
        raise ValueError("Invalid threshold")
    add=np.zeros(k.shape,bool)
    add[crop]=(prob>=threshold)&ring
    add&=~k
    # Reject isolated islands. Connectivity is to the original capsule, not
    # ground truth or another reader. Nothing within the original mask changes.
    n,labels=cv2.connectedComponents(add.astype(np.uint8),connectivity=8)
    near=cv2.dilate(k.astype(np.uint8),np.ones((3,3),np.uint8))>0
    touch=np.unique(labels[add&near])
    keep=np.isin(labels,touch)&add if n>1 else add
    result=base.copy()
    result[keep]=1
    return result,keep
