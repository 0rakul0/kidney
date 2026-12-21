import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from src.segmentation.experiments import continuous_guide as cg
from src.segmentation.experiments.g6g_context import recover
from src.segmentation.experiments.g6g_memory import ContinuousMemory, ContinuousFamily, VARIANTS


def sample():
    torch.manual_seed(21)
    x=torch.rand(1,3,32,40)
    x[:,2]=0
    x[:,2,4:27,6:32]=1
    return (torch.randn(1,4,32,40),torch.randn(1,128,4,5),torch.randn(1,4,5,4,5),
            torch.randn(1,4,4,5).softmax(1),x,torch.rand(1,7,32,40))


def test_identity_all_contexts_and_gradient():
    net=ContinuousMemory()
    data=sample()
    for v in (torch.zeros(1,4),torch.tensor([[.2,.5,.1,.1]])):
        z,aux=net(*data,v)
        assert torch.equal(z,data[0])
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for _ in range(3):
        opt.zero_grad()
        z,aux=net(*data,torch.tensor([[.2,.5,.1,.1]]))
        (z.square().mean()+aux['binary'].square().mean()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step()
    assert net.anatomy[0].weight.grad.abs().sum()>0
    z,aux=net(*data,torch.tensor([[.2,.5,.1,.1]]))
    alternate,_=net(*data,torch.tensor([[.4,.2,.2,.1]]))
    assert not torch.equal(z,alternate)
    outside=(data[4][:,2:3]==0).expand_as(z)
    assert torch.equal(z[outside],data[0][outside])
    assert (z-data[0]).abs().max()<=2.00001
    for i in range(4):
        assert not aux['peer_local'][:,i,i].any() and not aux['peer_global'][:,i,i].any()


def test_zero_context_and_invalid_context():
    net=ContinuousMemory()
    data=sample()
    _,aux=net(*data,torch.zeros(1,4))
    assert not aux['anatomy_token'].any()
    for v in (torch.zeros(1,3),torch.tensor([[float('nan'),0,0,0]]),-torch.ones(1,4)):
        with pytest.raises(ValueError):
            net(*data,v)


class FakeBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=nn.Module()
        self.base.encoder=nn.Module()
        enc=self.base.encoder
        enc.router=nn.Conv2d(128,4,1)
        enc.experts=nn.ModuleList(nn.Conv2d(128,5,1) for _ in range(4))
        self.feature=nn.Conv2d(3,128,1)

    def forward(self,x,sizes,*,guide,return_aux):
        enc=self.base.encoder
        f=self.feature(F.avg_pool2d(x,8))
        gates=enc.router(f).softmax(1)
        experts=torch.stack([branch(f) for branch in enc.experts],1)
        z=F.interpolate((gates[:,:,None]*experts[:,:,:4]).sum(1),size=x.shape[-2:],mode='bilinear',align_corners=False)
        return z,dict(gates=gates)


def test_wrapper_matched_capacity_frozen_and_hooks_removed():
    base=FakeBase()
    x,guide=sample()[4:]
    expected=base(x,[(32,40)],guide=guide,return_aux=True)[0].detach()
    counts=[]
    for arm in VARIANTS:
        net=ContinuousFamily(base,arm).train()
        counts.append(sum(p.numel() for p in net.parameters() if p.requires_grad))
        z,aux=net(x,[(32,40)],guide=guide,descriptor=torch.ones(1,4),return_aux=True)
        assert torch.equal(z,expected) and not base.training
        z.square().mean().backward()
        assert all(p.grad is None and not p.requires_grad for p in base.parameters())
        enc=base.base.encoder
        assert not enc.router._forward_pre_hooks and all(not e._forward_hooks for e in enc.experts)
    assert len(set(counts))==1


def retrieval(fallback=False):
    records=[dict(name=str(i),exam='e'+str(i),fold=i%3,
                  vector=np.full(len(cg.FIELDS),.1+i*.03)) for i in range(18)]
    exam,fold='e0',0
    eligible=cg.eligible(records,exam,fold)
    ranked=[dict(name=r['name'],exam=r['exam'],fold=r['fold'],score=.9-i*.035) for i,r in enumerate(eligible)]
    if fallback:
        ranked=ranked[:2]
    pred,prior,scale,sd,chosen,active=cg.estimate(eligible,ranked)
    query=dict(filename='0',exam=exam,excluded_fold=str(fold),split='train',active=int(active),
               n_neighbors=len(chosen),n_eligible_exams=len(eligible))
    for prefix,v in [('pred_',pred),('prior_',prior),('scale_',scale),('spread_',sd)]:
        query.update({prefix+f:float(x) for f,x in zip(cg.FIELDS,v)})
    neighbors=[dict(filename='0',query_exam=exam,split='train',**r) for r in chosen]
    return records,query,neighbors,exam,fold


def test_recover_ignores_query_annotation_fields():
    args=retrieval()
    vectors=recover(*args)
    assert not vectors['G6g_none'].any()
    assert not np.array_equal(vectors['G6g_individual'],vectors['G6g_mean'])
    query=args[1]
    for f in cg.FIELDS:
        query['ref_'+f]=float('nan')
        query['a_'+f]=-123
        query['b_'+f]=123
    other=recover(*args)
    assert all(np.array_equal(v,other[k]) for k,v in vectors.items())


def test_recover_rejects_excluded_fold_and_changed_weights():
    records,query,neighbors,exam,fold=retrieval()
    neighbors[0].update(name='3',exam='e3',fold=0)
    with pytest.raises(ValueError):
        recover(records,query,neighbors,exam,fold)
    records,query,neighbors,exam,fold=retrieval()
    neighbors[0]['weight']+=.1
    with pytest.raises(ValueError):
        recover(records,query,neighbors,exam,fold)


def test_recover_fallback_and_tamper():
    args=retrieval(True)
    v=recover(*args)
    assert np.array_equal(v['G6g_mean'],v['G6g_individual'])
    args[1]['pred_cec_mean_depth']+=.1
    with pytest.raises(ValueError):
        recover(*args)
