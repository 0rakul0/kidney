import torch
from src.segmentation.experiments.native_capsule import Capsule
from src.segmentation.experiments.distill_native_inner import confidence, masked_kd


def test_capsule_native_shape():
    with torch.no_grad():
        assert Capsule().eval()(torch.zeros(1,1,97,149)).shape==(1,1,97,149)


def test_confidence_limits():
    p=torch.tensor([[.25]*4,[1.,0.,0.,0.]])
    assert torch.allclose(confidence(p),torch.tensor([0.,1.]),atol=1e-5)


def test_confidence_kd_equal_weights_padding_and_gradients():
    valid=torch.tensor([[[True,True,False]]])
    z=torch.randn(1,4,1,3,requires_grad=True)
    target=torch.full_like(z,.25)
    ref=masked_kd(z,target,valid)
    for k in (valid,~valid):
        assert torch.allclose(ref,masked_kd(z,target,valid,k),atol=1e-6)
    target[0,:,0,0]=torch.tensor([1.,0,0,0])
    out=masked_kd(z,target,valid,valid)
    out.backward()
    assert torch.isfinite(z.grad).all() and not z.grad[:,:,:,2].any()
    a,b=[masked_kd(z,target,valid & (torch.arange(3)==i)) for i in range(2)]
    assert torch.allclose(out,(a+.1*b)/1.1,atol=1e-5)
