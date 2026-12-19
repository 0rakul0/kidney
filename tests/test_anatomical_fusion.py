import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from src.segmentation.experiments.anatomical_fusion import (
    geometry, pack_guides, AnatomicalFusion, GuidedFamily)


def test_geometry_and_flip():
    k = np.zeros((15,19), bool)
    k[2:12,3:14] = True
    g = geometry(k)
    assert g.shape == (2,15,19) and np.isfinite(g).all()
    assert not g[:,~k].any() and g.max() <= 1
    np.testing.assert_allclose(g[:,:,::-1],geometry(k[:,::-1]),atol=1e-6)
    assert not geometry(np.zeros_like(k)).any()
    a = np.concatenate((np.zeros((5,15,19),np.float32),g))
    p = pack_guides([a],(16,24),"cpu",True)
    torch.testing.assert_close(p[0,:,:15,:19],torch.from_numpy(a[:,:,::-1].copy()))
    assert not p[...,19:].any() and not p[...,15:,:].any()


def test_fusion_neutral_and_trainable():
    torch.manual_seed(42)
    block = AnatomicalFusion()
    visual = torch.rand(2,128,3,4)
    guide = torch.rand(2,7,24,32)
    y,att = block(visual,guide)
    torch.testing.assert_close(y,visual,rtol=0,atol=0)
    assert att.shape == (2,1,3,4) and (att>=0).all() and (att<=1).all()
    opt = torch.optim.SGD(block.parameters(),lr=.1)
    (y.square().mean()).backward()
    assert block.residual.weight.grad.abs().sum()>0
    opt.step(); opt.zero_grad()
    y,_=block(visual,guide)
    assert not torch.equal(y,visual)
    y.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in block.encoder.parameters())
    guide[:,4]=0
    y,att=block(visual,guide)
    torch.testing.assert_close(y,visual,rtol=0,atol=0)
    assert not att.any()


class View(nn.Module):
    def __init__(self,channels_last=False):
        super().__init__()
        self.channels_last=channels_last
        self.conv=nn.Conv2d(3,128,1)
    def forward_features(self,x):
        y=self.conv(F.adaptive_avg_pool2d(x,(4,4)))
        return y.permute(0,2,3,1) if self.channels_last else y


class Dummy(nn.Module):
    arm=8
    def __init__(self):
        super().__init__()
        e=self.encoder=nn.Module()
        e.inspect=False
        e.detail=nn.Sequential(nn.Conv2d(3,64,4,stride=4),nn.GELU())
        e.native=nn.Conv2d(64,128,2,stride=2)
        e.views=nn.ModuleList([View(),View()]); e.swin=View(True)
        e.proj=nn.ModuleList([nn.Identity() for _ in range(3)])
        e.concat=nn.Conv2d(512,128,1)
        e.cross=lambda stack:stack.mean(1)
        e.decode=nn.Sequential(nn.Conv2d(192,64,1),nn.PixelShuffle(4))
        e.router=nn.Conv2d(128,4,1)
        e.experts=nn.ModuleList([nn.Conv2d(128,5,1) for _ in range(4)])


def test_guided_odd_sizes_padding_and_gradients():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    base=Dummy()
    x=torch.rand(2,3,17,25); x[:,2]=1
    sizes=[(17,25),(11,19)]
    g=torch.rand(2,7,17,25)
    g[:,4]=0
    control=GuidedFamily(base,"G3b",0.)
    model=GuidedFamily(base,"G4",.5)
    z0=control(x,sizes,guide=g)
    z,aux=model(x,sizes,True,guide=g)
    torch.testing.assert_close(z,z0,rtol=0,atol=0)
    assert z.shape==(2,4,17,25)
    assert aux["binary"].shape==z.shape
    torch.testing.assert_close(aux["gates"].sum(1),torch.ones_like(aux["gates"][:,0]))
    g[:,4]=1
    z,aux=model(x,sizes,True,guide=g)
    assert not torch.equal(z,z0)
    changed=g.clone(); changed[1,:,11:,:]=0; changed[1,:,:,19:]=0
    torch.testing.assert_close(model(x,sizes,guide=changed),z,rtol=0,atol=0)
    (z.square().mean()+aux["binary"].square().mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.fusion.residual.weight.grad.abs().sum()>0
    with pytest.raises(ValueError): model(x,sizes)


def test_real_family_parity():
    pytest.importorskip("timm")
    from src.segmentation.experiments.family_f import FamilyF
    from src.segmentation.experiments.anatomical_router import AtlasGuided
    torch.set_num_threads(2)
    torch.manual_seed(42)
    base=FamilyF(8).eval()
    x=torch.rand(1,3,65,81); x[:,2]=(x[:,2]>.4).float()
    guide=torch.rand(1,7,65,81)
    sizes=[(65,81)]
    with torch.inference_mode():
        expected=base(x,sizes)
        torch.testing.assert_close(GuidedFamily(base,"G3b",0).eval()(x,sizes,guide=guide),expected)
        old=AtlasGuided(base,{},.5).eval()(x,sizes,guide=guide[:,:5])
        torch.testing.assert_close(GuidedFamily(base,"G3b",.5).eval()(x,sizes,guide=guide),old)
        torch.testing.assert_close(GuidedFamily(base,"G4",.5).eval()(x,sizes,guide=guide),old)
