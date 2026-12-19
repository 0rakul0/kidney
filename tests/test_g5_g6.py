import cv2
import numpy as np
import torch
from src.segmentation.experiments import g5_internal_registration as g5
from src.segmentation.experiments import g6_cortical_recovery as g6


def example():
    yy,xx=np.mgrid[:96,:128]
    k=((xx-64)/48)**2+((yy-48)/34)**2<1
    c=np.exp(-((xx-52)**2+(yy-48)**2)/150).astype(np.float32)*k
    m=(1-c)*.55*k
    guide=np.stack([(1-c-m)*k,m,c,np.zeros_like(c),k,
                    g5.distance(k)/35,np.zeros_like(c)]).astype(np.float32)
    image=np.uint8((40+170*np.exp(-((xx-65)**2+(yy-48)**2)/150))*k)
    return image,k,guide


def test_g5_uses_internal_signal_and_preserves_mask():
    image,k,guide=example()
    refined,info=g5.refine(image,k,guide)
    assert info["accepted"]==1
    assert info["score_after"]>info["score_before"]
    assert np.hypot(info["dx"],info["dy"])<=info["limit_px"]+1e-5
    assert refined.shape==guide.shape and np.isfinite(refined).all()
    assert not refined[:5,~k].any()
    supported=refined[4]>1e-6
    np.testing.assert_allclose(refined[:3].sum(0)[supported],1,atol=1e-5)
    np.testing.assert_array_equal(refined[5:],guide[5:])
    assert g5.center(refined[2]*refined[4])[0]>g5.center(guide[2]*guide[4])[0]


def test_g5_no_evidence_returns_original():
    _,k,guide=example()
    refined,info=g5.refine(np.zeros(k.shape,np.uint8),k,guide)
    assert not info["accepted"]
    np.testing.assert_array_equal(refined,guide)


def test_g6_band_unknown_labels_and_additive_recovery():
    image,k,_=example()
    planes,ring,crop,width=g6.peripheral_input(image,k)
    assert planes.shape==(5,*ring.shape) and 4<=width<=32
    assert not (ring&k[crop]).any()
    near=cv2.dilate(k.astype(np.uint8),np.ones((3,3),np.uint8))>0
    true=(near&~k)
    labels=np.zeros(k.shape,np.uint8)
    labels[true]=1
    manual=near.copy()
    # Unknown annotated-capsule interior does not become a negative label.
    unknown=(cv2.dilate(near.astype(np.uint8),np.ones((3,3),np.uint8))>0)&~near
    manual|=unknown
    target,valid=g6.supervision([(labels,manual)],ring,crop)
    assert not valid[unknown[crop]&ring].any()
    assert target[true[crop]&ring].min()==1
    base=np.zeros(k.shape,np.uint8)
    base[k]=2
    pred,added=g6.combine(base,k,planes[4],ring,crop,.5)
    np.testing.assert_array_equal(pred[k],base[k])
    assert added.any() and (pred[added]==1).all()
    assert not (added&k).any()
    band=np.zeros(k.shape,bool); band[crop]=ring
    assert not (added&~band).any()
    pred,added=g6.combine(base,k,np.zeros_like(ring,np.float32),ring,crop,.5)
    np.testing.assert_array_equal(pred,base)
    assert not added.any()


def test_g6_gradients_and_empty_capsule():
    torch.set_num_threads(2)
    net=g6.RecoveryNet()
    x=torch.rand(1,5,24,32)
    y=torch.zeros(1,24,32); y[:,:,8:12]=1
    valid=torch.ones_like(y,dtype=torch.bool)
    z=net(x)
    assert z.shape==y.shape
    loss=g6.recovery_loss(z,y,valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    planes,ring,crop,width=g6.peripheral_input(np.zeros((8,8),np.uint8),np.zeros((8,8),bool))
    assert width==0 and not ring.any()
