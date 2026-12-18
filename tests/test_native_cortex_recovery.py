import torch
import numpy as np
from src.segmentation.experiments.guard_native_capsule import guard
from src.segmentation.experiments.recover_native_capsule import decide,quality
from src.segmentation.experiments.distill_native_inner import cortical_tversky


def test_area_guard_and_tiny_exception():
    a=np.zeros((30,30),bool)
    a[0]=True
    assert guard(a,np.ones_like(a))
    assert not guard(a,a)
    assert not guard(a&False,a)


def test_recovery_confidence():
    a=np.zeros((30,30),np.float32)
    a[5:20,5:20]=1
    m,q=quality(a,a)
    assert q==1 and decide(m,q,m,.9)=='keep'
    assert quality(a,a[:,::-1])[1]<q
    assert decide(m,.8,m,.92)=='blend'
    assert decide(m&False,0,m,.8)=='replace'


def test_tversky_misses_and_padding():
    y=torch.tensor([[[1,1,0,0]]])
    valid=torch.tensor([[[True,True,True,False]]])
    z=torch.zeros(1,4,1,4,requires_grad=True)
    loss=cortical_tversky(z,y,valid)
    assert abs(loss.item()-(1-.5/(.35*.75+.65*2)))<1e-5
    loss.backward()
    assert torch.isfinite(z.grad).all() and not z.grad[...,3].any()
    assert z.grad[0,1,0,0]<0 and z.grad[0,1,0,2]>0
