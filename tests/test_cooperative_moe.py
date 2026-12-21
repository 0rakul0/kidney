import pytest
import torch
from src.segmentation.experiments.cooperative_moe import CooperativeAdapter, PeerAttention, pose, capture


def sample():
    torch.manual_seed(5)
    x=torch.rand(1,3,32,40)
    x[:,2]=0
    x[:,2,4:27,6:32]=1
    return (torch.randn(1,4,32,40),torch.randn(1,128,4,5),torch.randn(1,4,5,4,5),
            torch.randn(1,4,4,5).softmax(1),x,torch.rand(1,7,32,40))


@pytest.mark.parametrize('variant',['G6c','G6d','G6e'])
def test_identity_and_gradients(variant):
    adapter=CooperativeAdapter(variant)
    data=sample()
    z,aux=adapter(*data)
    assert torch.equal(z,data[0])
    loss=z.square().mean()+aux['binary'].square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.parameters())
    torch.optim.AdamW(adapter.parameters(),lr=.001).step()
    out,_=adapter(*data)
    outside=(data[4][:,2:3]==0).expand_as(out)
    assert torch.equal(out[outside],data[0][outside])
    assert not torch.equal(out,data[0])
    assert (out-data[0]).abs().max()<=3.00001


def test_pose_empty_and_flip():
    x=sample()[4][:,2:3]
    assert torch.allclose(pose(x.flip(-1)),pose(x).flip(-1),atol=1e-6)
    empty=pose(torch.zeros_like(x))
    assert torch.isfinite(empty).all() and not empty.any()


def test_peers_exclude_self_and_exchange():
    peer=PeerAttention()
    local=torch.randn(1,4,32,4,5)
    evidence=torch.randn(1,4,4,5)
    occ=torch.ones(1,1,4,5)
    msg,a,ag=peer(local,evidence,occ)
    for i in range(4):
        assert not a[:,i,i].any() and not ag[:,i,i].any()
    assert torch.allclose(a.sum(2),torch.ones_like(a.sum(2)))
    changed=local.clone()
    changed[:,1]+=3
    assert not torch.allclose(msg[:,0],peer(changed,evidence,occ)[0][:,0])


def test_empty_mask_no_correction():
    adapter=CooperativeAdapter('G6e')
    for head in adapter.heads:
        torch.nn.init.ones_(head.bias)
    torch.nn.init.ones_(adapter.refine[-1].bias)
    data=list(sample())
    data[4][:,2]=0
    z,aux=adapter(*data)
    assert torch.equal(z,data[0]) and torch.isfinite(z).all()


def test_capture_wrapper_freezes_and_removes_hooks():
    from torch import nn
    from torch.nn import functional as F
    from src.segmentation.experiments.cooperative_moe import CooperativeFamily

    class FakeBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.base=nn.Module()
            self.base.encoder=nn.Module()
            e=self.base.encoder
            e.router=nn.Conv2d(128,4,1)
            e.experts=nn.ModuleList(nn.Conv2d(128,5,1) for _ in range(4))
            self.feature=nn.Conv2d(3,128,1)

        def forward(self,x,sizes,*,guide,return_aux):
            enc=self.base.encoder
            f=self.feature(F.avg_pool2d(x,8))
            g=enc.router(f).softmax(1)
            e=torch.stack([branch(f) for branch in enc.experts],1)
            z=F.interpolate((g[:,:,None]*e[:,:,:4]).sum(1),size=x.shape[-2:],mode='bilinear',align_corners=False)
            return z,dict(gates=g)

    base=FakeBase()
    data=sample()
    x,guide=data[4:]
    expected=base(x,[(32,40)],guide=guide,return_aux=True)[0].detach()
    net=CooperativeFamily(base,'G6d').train()
    assert not base.training
    z,aux=net(x,[(32,40)],guide=guide,return_aux=True)
    assert torch.equal(z,expected)
    (z.square().mean()+aux['binary'].square().mean()).backward()
    assert all(p.grad is None and not p.requires_grad for p in base.parameters())
    assert all(p.grad is not None for p in net.adapter.parameters())
    enc=base.base.encoder
    assert not enc.router._forward_pre_hooks and all(not e._forward_hooks for e in enc.experts)
