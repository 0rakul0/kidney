import numpy as np
import torch
from src.segmentation.experiments import g6b_selective_refinement as r


def example():
    k=np.zeros((64,64),bool)
    k[12:52,12:52]=True
    image=np.uint8(k*120)
    item=r.prepare(image,k)
    _,outer,inner,crop,_=item
    assert crop==(slice(0,64),slice(0,64))
    return k,item


def test_targets_keep_unknown_cortex_unknown():
    k,item=example()
    _,outer,inner,crop,_=item
    labels=np.zeros(k.shape,np.uint8)
    labels[12:15,25:30]=1
    y,valid=r.targets([(labels,k)],outer|inner,crop)
    assert not valid[0,12,15]
    assert valid[1,12,15] and y[1,12,15]==0
    assert valid[0,11,25] and y[0,11,25]==0 and y[1,11,25]==1
    assert y[0,12,25]==1
    assert not valid[:,30,30].any()


def test_majority_bidirectional_and_protection():
    k,item=example()
    base=k.astype(np.uint8)
    base[12:14,32:38]=2
    base[25:35,25:35]=3
    p=np.full((2,*k.shape),.5,np.float32)
    p[:,25:30,10:12]=np.array([.98,.02])[:,None,None]
    p[:,12:14,20:25]=np.array([.02,.98])[:,None,None]
    p[:,12:14,32:38]=np.array([.02,.98])[:,None,None]
    p[:,25:35,25:35]=np.array([.02,.98])[:,None,None]
    p[:,3:5,3:5]=np.array([.98,.02])[:,None,None]
    pred,a,b=r.apply_ensemble(base,k,item,[p,p,np.full_like(p,.5)],dict(add=.85,remove=.85))
    assert a.sum()==10 and b.sum()==10
    assert np.array_equal(pred==2,base==2) and np.array_equal(pred==3,base==3)
    assert not a[3:5,3:5].any()
    assert np.all(pred[a]==1) and np.all(pred[b]==0)
    pred,a,b=r.apply_ensemble(base,k,item,[p,np.full_like(p,.5),np.full_like(p,.5)],dict(add=.85,remove=.85))
    assert not a.any() and not b.any() and np.array_equal(pred,base)
    pred,a,b=r.apply_ensemble(base,k,item,[p,p,p],dict(add=.85,remove=.85),True)
    assert a.sum()==10 and not b.any()


def test_area_limit_and_disabled_actions():
    k,item=example()
    base=k.astype(np.uint8)
    p=np.zeros((2,*k.shape),np.float32)
    p[0]=1
    pred,a,b=r.apply_ensemble(base,k,item,[p],dict(add=.5,remove=.5))
    assert not a.any() and not b.any() and np.array_equal(pred,base)
    p[:]=.5
    p[:,25:30,10:12]=np.array([.99,.01])[:,None,None]
    pred,a,b=r.apply_ensemble(base,k,item,[p],dict(add=r.DISABLED,remove=r.DISABLED))
    assert not a.any() and not b.any() and np.array_equal(pred,base)


def test_calibration_uses_precision_and_abstains():
    k,item=example()
    x,outer,inner,_,_=item
    p=np.full((2,*k.shape),.5,np.float32)
    p[:,25:30,10:12]=np.array([.95,.05])[:,None,None]
    p[:,35:40,10:12]=np.array([.65,.35])[:,None,None]
    y=np.zeros_like(p)
    y[0,25:30,10:12]=1
    v=np.broadcast_to(outer|inner,p.shape).copy()
    records=[dict(exam=str(i),prob=p,x=x,outer=outer,inner=inner,target=y,valid=v) for i in range(5)]
    t,rows=r.calibrate(records,min_pixels=10)
    assert .65<t['add']<=.95 and t['remove']==r.DISABLED
    assert any(q['eligible'] for q in rows if q['action']=='add')
    t,_=r.calibrate(records[:1],min_pixels=1)
    assert t==dict(add=r.DISABLED,remove=r.DISABLED)
    for z in records:
        z['valid']=np.zeros_like(v)
    t,_=r.calibrate(records,min_pixels=10)
    assert t==dict(add=r.DISABLED,remove=r.DISABLED)


def test_gradient_and_empty_capsule():
    torch.set_num_threads(2)
    net=r.Refiner()
    x=torch.rand(1,5,24,32)
    y=torch.zeros(1,2,24,32)
    y[:,0,:,8:12]=1
    y[:,1,:,20:]=1
    valid=torch.ones_like(y,dtype=torch.bool)
    logits=net(x)
    assert logits.shape==y.shape
    loss=r.loss_fn(logits,y,valid)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters())
    k=np.zeros((8,8),bool)
    item=r.prepare(np.zeros_like(k,np.uint8),k)
    out,a,b=r.apply_ensemble(k.astype(np.uint8),k,item,[np.zeros((2,1,1))],dict(add=.5,remove=.5))
    assert not out.any() and not a.any() and not b.any()
