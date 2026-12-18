import torch
import pytest
from src.segmentation.experiments.native_architectures import build, UNet
from src.segmentation.experiments.scale_experts import edge_target,edge_loss,scale_view

@pytest.mark.parametrize("arm",[1,2,3,4,5])
def test_preserve_and_backward(arm):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    base=UNet(3,4,32).eval()
    model=build(arm,base).eval()
    x=torch.rand(2,3,48,64)
    with torch.no_grad():
        ref=base(x)
    if arm==1:
        assert sum(p.numel() for p in model.parameters())==17465956
        z=model(x)
    else:
        model.inspect_scales=True
        z,edge=model(x,[(41,55),(48,64)],True)
        if arm>=3:
            assert torch.allclose(model.last_weights.sum(1),torch.ones(2,6,8))
        if arm==5:
            assert edge.shape==(2,3,48,64)
    assert torch.allclose(z,ref,rtol=1e-4,atol=1e-6)
    loss=z.square().mean()
    if arm==5:
        valid=torch.ones(2,48,64,dtype=torch.bool)
        y=torch.randint(0,4,(2,48,64))
        loss=loss+edge_loss(edge,y,y.flip(2),valid)*.1
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if arm>=2:
        with torch.no_grad():
            assert model(x[:1,:,:41,:55]).shape==(1,4,41,55)


def test_scale_mask_and_padding():
    x=torch.ones(1,3,48,64)
    x[:,2,:36,:27]=0
    a=scale_view(x,(36,51),256)
    x[:,:,36:]=128
    assert torch.equal(a,scale_view(x,(36,51),256))
    assert torch.equal(a[:,0]*a[:,2],a[:,1])
    assert torch.equal(a[:,2],a[:,2].round())


def test_no_edges_at_padding():
    y=torch.zeros(2,32,32,dtype=torch.long)
    y[:,:20,:20]=1
    valid=y>0
    assert not edge_target(y,valid).any()
    y[:,10,10]=2
    assert edge_target(y,valid).sum()==36
