"""Native cortical supervision for F11–F14. Distance labels are training only."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .scale_experts import edge_target


def distance_map(item,second):
    # Shortest distance to the outside plus distance to medulla at each
    # cortical pixel. Use the same predicted capsule for both readers.
    kidney=item[2].numpy()>0
    depth=cv2.distanceTransform(np.pad(kidney.astype("uint8"),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    total=np.zeros_like(depth)
    count=np.zeros_like(depth)
    for labels in (item[3].numpy(),second.numpy()):
        if not (labels==2).any():
            continue
        med=cv2.distanceTransform((labels!=2).astype("uint8"),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        mask=(labels==1)&kidney
        total[mask]+=(depth+med)[mask]
        count[mask]+=1
    total/=max(1.,float(np.sqrt(kidney.sum())))
    return torch.from_numpy(np.stack((total/np.maximum(count,1),count*.5)))


def distance_batch(cache,ids,shape,flip):
    batch=torch.zeros(len(ids),2,*shape,dtype=torch.float32)
    for j,i in enumerate(ids):
        t=cache[i]
        h,w=t.shape[-2:]
        batch[j,:,:h,:w]=t.flip(2) if flip else t
    return batch.cuda()


def cortex_losses(aux,a,b,valid,dist=None):
    losses={}
    if "cortical_edge" in aux:
        logits=aux["cortical_edge"].float()
        ref=.5*(edge_target(a,valid)[:,0]+edge_target(b,valid)[:,0])
        p=logits.sigmoid()*valid
        dice=1-(2*(p*ref).sum()+1)/(p.sum()+ref.sum()+1)
        bce=F.binary_cross_entropy_with_logits(logits,ref,reduction="none")
        losses["train_cortex_edge"]=dice+(bce*valid).sum()/valid.sum().clamp_min(1)
    if "distance" in aux:
        pred=F.softplus(aux["distance"].float())
        weights=dist[:,1]*valid
        error=F.smooth_l1_loss(pred,dist[:,0],reduction="none",beta=.05)
        losses["train_distance"]=(error*weights).sum()/weights.sum().clamp_min(1)
    return losses


class CortexHeads(nn.Module):
    def __init__(self,arm,conv):
        super().__init__()
        if arm in (12,14):
            self.boundary=nn.Sequential(conv(192,64),nn.Conv2d(64,16,1),nn.PixelShuffle(4))
            self.refine=nn.Sequential(conv(192,64),nn.Conv2d(64,16,1),nn.PixelShuffle(4))
        if arm in (13,14):
            self.distance=nn.Sequential(conv(192,64),nn.Conv2d(64,16,1),nn.PixelShuffle(4))

    def forward(self,features,z,h,w,return_aux):
        aux={}
        if hasattr(self,"boundary"):
            edge=self.boundary(features)
            correction=edge.sigmoid()*self.refine(features)
            z=torch.cat((z[:,:1],z[:,1:2]+correction,z[:,2:]),1)
            if return_aux:
                aux["cortical_edge"]=edge[:,0,:h,:w]
        if return_aux and hasattr(self,"distance"):
            aux["distance"]=self.distance(features)[:,0,:h,:w]
        return z,aux
