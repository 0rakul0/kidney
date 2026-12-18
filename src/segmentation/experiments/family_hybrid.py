"""Four independent views, native-query attention and dense spatial mixture."""
import torch
from torch import nn
from torch.nn import functional as F
from timm.models.convnext import ConvNeXt
from timm.models.swin_transformer import SwinTransformer
from .family_f import project,resize
from .scale_experts import scale_view,edge_target


def conv(cin,cout,stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.GroupNorm(8,cout),nn.GELU())


class Hybrid(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.inspect=False
        self.views=nn.ModuleList([ConvNeXt(num_classes=0,depths=(2,2,5,2),dims=(48,96,192,384),
                                         global_pool="") for _ in range(2)])
        self.swin=SwinTransformer(img_size=512,embed_dim=72,depths=(2,2,6,2),window_size=8,
                                  num_heads=(3,6,12,24),num_classes=0,global_pool="")
        self.proj=nn.ModuleList(project(c,128) for c in (384,384,576))
        self.detail=nn.Sequential(conv(3,32,2),conv(32,64,2),conv(64,64))
        self.native=nn.Sequential(conv(64,128,2),conv(128,128),conv(128,128))
        self.concat=nn.Sequential(project(512,256),conv(256,128))
        self.decode=nn.Sequential(conv(192,96),conv(96,64),nn.Conv2d(64,64,1),nn.PixelShuffle(4))
        if arm>=4:
            self.query=nn.Conv2d(128,128,1)
            self.kv=nn.Conv2d(128,256,1)
            self.attended=project(128,128)
        if arm>=5:
            self.router=nn.Sequential(conv(128,64),nn.Conv2d(64,4,1))
            self.experts=nn.ModuleList(nn.Sequential(conv(128,256),conv(256,256),conv(256,128),
                                                     nn.Conv2d(128,5,1)) for _ in range(4))

    def cross(self,stack):
        # Four heads per position, one native query and four aligned key/value pairs.
        b,n,c,h,w=stack.shape
        q=self.query(stack[:,-1]).reshape(b,1,4,32,h,w)
        k,v=self.kv(stack.flatten(0,1)).reshape(b,n,2,4,32,h,w).unbind(2)
        weights=((q*k).float().sum(3)/32**.5).softmax(1)
        if self.inspect:
            self.scale_weights=weights.mean(2).detach()
        return self.attended((weights.unsqueeze(3)*v).sum(1).reshape(b,c,h,w))

    def forward(self,x,sizes,return_aux):
        h,w=x.shape[-2:]
        x=F.pad(x,(0,-w%8,0,-h%8))
        detail=self.detail(x)
        native=self.native(detail)
        levels=[]
        for i,side in enumerate((256,384,512)):
            view=torch.cat([scale_view(x[j:j+1],size,side) for j,size in enumerate(sizes)])
            feat=(self.views[i].forward_features(view) if i<2 else
                  self.swin.forward_features(view).permute(0,3,1,2))
            feat=self.proj[i](feat)
            aligned=[]
            for j,(a,b) in enumerate(sizes):
                gh,gw=(a+7)//8,(b+7)//8
                aligned.append(F.pad(resize(feat[j:j+1],(gh,gw)),
                                     (0,native.shape[-1]-gw,0,native.shape[-2]-gh)))
            levels.append(torch.cat(aligned))
        levels.append(native)
        fused=self.concat(torch.cat(levels,1))
        if self.arm>=4:
            fused=fused+self.cross(torch.stack(levels,1))
        z=self.decode(torch.cat((detail,resize(fused,detail.shape[-2:])),1))
        aux={}
        if self.arm>=5:
            weights=self.router(fused).float().softmax(1)
            if self.inspect:
                self.route_weights=weights.detach()
            experts=torch.stack([branch(fused) for branch in self.experts],1)
            residual=(weights[:,:,None]*experts[:,:,:4]).sum(1)
            z=z+resize(residual,x.shape[-2:])
            if return_aux:
                aux["binary"]=resize(experts[:,:,4].float(),x.shape[-2:])[...,:h,:w]
        return z[...,:h,:w],aux


def specialist_losses(aux,z,a,b,valid,kidney,arm):
    logits=aux["binary"].float()
    def targets(y):
        masks=torch.stack([y==i for i in (1,2,3)],1).float()
        return torch.cat([masks,edge_target(y,valid).amax(1,keepdim=True)],1)
    ref=.5*(targets(a)+targets(b))
    mask=valid[:,None]
    prob=logits.sigmoid()*mask
    dims=(0,2,3)
    dice=1-(2*(prob*ref).sum(dims)+1)/((prob+ref*mask).sum(dims)+1)
    bce=F.binary_cross_entropy_with_logits(logits,ref,reduction="none")
    scores=dice+(bce*mask).sum(dims)/mask.sum().clamp_min(1)
    result=dict(zip(("train_cortex_aux","train_medulla_aux","train_cec_aux","train_edge_loss"),scores))
    result["train_experts"]=scores.mean()
    if arm==6:
        # Soft penalty only. Spare locations where either reader marks central echoes.
        p=z.float().softmax(1)
        outside=valid & ~kidney
        near=F.max_pool2d(outside.float()[:,None],7,1,3)[:,0]>0
        rim=valid & kidney & near & (ref[:,2]==0)
        outer=((1-p[:,0])*outside).sum()/outside.sum().clamp_min(1)
        contact=(p[:,3]*rim).sum()/rim.sum().clamp_min(1)
        result.update(train_outer=outer,train_cec_rim=contact,train_anatomy=outer+contact)
    return result
