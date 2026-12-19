"""Native-grid segmentation without a U-Net student or student checkpoint."""
import torch
from torch import nn
from torch.nn import functional as F


def resize(t,size):
    return F.interpolate(t,size=size,mode="bilinear",align_corners=False)


def project(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.GroupNorm(8,cout),nn.GELU())


class FamilyF(nn.Module):
    context=True  # accepts valid crop dimensions for the shared evaluator

    def __init__(self,arm,stabilize=False):
        super().__init__()
        self.arm=arm
        if stabilize and arm!=2:
            raise ValueError("F2b only")
        self.stabilize=stabilize
        if arm==0:
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
            cfg=SegformerConfig(num_labels=4,hidden_sizes=[64,128,320,512],
                                depths=[2]*4,decoder_hidden_size=256)
            self.encoder=SegformerForSemanticSegmentation(cfg)
        elif arm in (1,2):
            import timm
            self.encoder=(timm.create_model("hrnet_w30",features_only=True,
                          feature_location="",out_indices=(1,2,3,4)) if arm==1 else
                          timm.create_model("convnext_tiny",features_only=True))
            self.projections=nn.ModuleList(project(c,96) for c in self.encoder.feature_info.channels())
            self.head=nn.Sequential(project(384,128),nn.Conv2d(128,4,1))
        elif arm in range(3,15):
            from .family_hybrid import Hybrid
            self.encoder=Hybrid(arm)
        else:
            raise ValueError(arm)

    def forward(self,x,sizes=None,return_aux=False):
        h,w=x.shape[-2:]
        aux={}
        if self.arm>=3:
            z,aux=self.encoder(x,sizes or [(h,w)]*len(x),return_aux)
        else:
            x=F.pad(x,(0,-w%32,0,-h%32))
            if self.stabilize:
                x=(x-.5)*2
            if self.arm==0:
                z=self.encoder(pixel_values=x).logits
            else:
                features=self.encoder(x)
                size=features[0].shape[-2:]
                z=self.head(torch.cat([resize(p(t),size) for p,t in zip(self.projections,features)],1))
            z=resize(z,x.shape[-2:])[...,:h,:w]
        return (z,aux) if return_aux else z
