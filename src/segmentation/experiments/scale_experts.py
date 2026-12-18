"""Multiscale residual encoder, spatial scale attention and class-specific decoders."""
import torch
from torch import nn
from torch.nn import functional as F


def block(cin,cout,stride=1,k=3):
    return nn.Sequential(nn.Conv2d(cin,cout,k,stride,padding=k//2,bias=False),
                         nn.GroupNorm(8,cout),nn.SiLU())


def zero_head(cin,cout):
    layer=nn.Conv2d(cin,cout,1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class SharedContext(nn.Module):
    """All four views share weights. Spatial fusion takes place at 1/8 resolution."""
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(block(3,32,2,5),block(32,64,2),block(64,96,2),block(96,96))
        self.deep=nn.Sequential(block(96,192,2),block(192,256),block(256,128,1,1))
        self.merge=block(224,96,1,1)

    def forward(self,x):
        f=self.encode(x)
        g=F.interpolate(self.deep(f),size=f.shape[-2:],mode='bilinear',align_corners=False)
        return self.merge(torch.cat((f,g),1))


def scale_view(x,shape,side):
    h,w=shape
    crop=x[:,:,:h,:w]
    image=F.interpolate(crop[:,:1],size=(side,side),mode='bilinear',align_corners=False,antialias=True)
    mask=F.interpolate(crop[:,2:3],size=(side,side),mode='nearest-exact')
    return torch.cat((image,image*mask,mask),1)


class Expert(nn.Module):
    """Independent residual decoder from 1/8 to full resolution."""
    def __init__(self,channels):
        super().__init__()
        self.coarse=block(384,64,1,1)
        self.mid=block(64+192,48)
        self.fine=block(48+96,24)
        self.output=nn.Sequential(zero_head(24,4*channels),nn.PixelShuffle(2))

    def forward(self,a,b,c):
        f=self.coarse(a)
        f=self.mid(torch.cat((F.interpolate(f,scale_factor=2,mode='nearest'),b),1))
        f=self.fine(torch.cat((F.interpolate(f,scale_factor=2,mode='nearest'),c),1))
        return self.output(f)


class MultiScale(nn.Module):
    def __init__(self,core,arm):
        super().__init__()
        assert arm in (2,3,4,5)
        self.arm=arm
        self.core=core
        self.context=SharedContext()
        self.inject=nn.Sequential(block(96,192),zero_head(192,384))
        if arm>=3:
            self.attention=nn.Sequential(block(4*96,64,1,1),zero_head(64,4))
        if arm>=4:
            self.experts=nn.ModuleList([Expert(1) for _ in range(3)])
        if arm==5:
            self.boundary=Expert(3)
        self.inspect_scales=False

    def fuse(self,x,sizes):
        views=[]
        for side in (256,384,512,None):
            if side:
                v=torch.cat([scale_view(x[j:j+1],hw,side) for j,hw in enumerate(sizes)])
                encoded=self.context(v)
            aligned=[]
            for j,(h,w) in enumerate(sizes):
                gh,gw=(h+7)//8,(w+7)//8
                if side:
                    f=F.interpolate(encoded[j:j+1].float(),size=(gh,gw),mode='bilinear',align_corners=False)
                else:
                    f=self.context(x[j:j+1,:,:h,:w]).float()
                aligned.append(F.pad(f,(0,x.shape[3]//8-gw,0,x.shape[2]//8-gh)))
            views.append(torch.cat(aligned,0))
        stack=torch.stack(views,1)
        if self.arm==2:
            return stack.mean(1)
        weights=self.attention(torch.cat(views,1)).float().softmax(1)
        if self.inspect_scales:
            self.last_weights=weights.detach()
        return (stack*weights[:,:,None]).sum(1)

    def forward(self,x,sizes=None,return_aux=False):
        h,w=x.shape[-2:]
        if sizes is None:
            sizes=[(h,w)]*len(x)
        assert len(sizes)==len(x)
        if h%16 or w%16:
            x=F.pad(x,(0,-w%16,0,-h%16))
        core=self.core
        d1=core.down1(x)
        d2=core.down2(core.pool(d1))
        d3=core.down3(core.pool(d2))
        d4=core.down4(core.pool(d3))
        b=core.bottleneck(core.pool(d4))
        u4=core.conv4(torch.cat((core.up4(b),d4),1))
        u4=u4+self.inject(self.fuse(x,sizes))
        u3=core.conv3(torch.cat((core.up3(u4),d3),1))
        u2=core.conv2(torch.cat((core.up2(u3),d2),1))
        u1=core.conv1(torch.cat((core.up1(u2),d1),1))
        z=core.final(u1)
        if self.arm>=4:
            residual=torch.cat([branch(u4,u3,u2) for branch in self.experts],1)
            z=torch.cat((z[:,:1],z[:,1:]+residual),1)
        z=z[:,:,:h,:w]
        if return_aux:
            edge=self.boundary(u4,u3,u2)[:,:,:h,:w] if self.arm==5 else None
            return z,edge
        return z


def edge_target(y,valid):
    binary=torch.stack([y==c for c in (1,2,3)],1).float()
    # Compare only valid neighbors, never create a boundary against padding.
    hi=F.max_pool2d(binary*valid[:,None],3,1,1)
    lo=-F.max_pool2d(-binary.masked_fill(~valid[:,None],1.),3,1,1)
    return (hi-lo)*valid[:,None]


def edge_loss(logits,a,b,valid):
    target=(edge_target(a,valid)+edge_target(b,valid))*.5
    p=logits.float().sigmoid()*valid[:,None]
    dims=(0,2,3)
    dice=1-((2*(p*target).sum(dims)+1)/(p.sum(dims)+target.sum(dims)+1)).mean()
    bce=F.binary_cross_entropy_with_logits(logits.float(),target,reduction='none')
    return dice+(bce*valid[:,None]).sum()/(3*valid.sum().clamp_min(1))
