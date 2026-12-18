import torch
import pytest
from src.segmentation.experiments.distill_native_inner import cortical_tversky


@pytest.mark.parametrize('beta',[.65,.80,.95])
def test_soft_tversky_fractional_counts(beta):
    a=torch.tensor([[[1,2,3,0]]])
    b=torch.tensor([[[1,1,3,1]]])
    v=torch.tensor([[[True,True,True,False]]])
    z=torch.zeros(1,4,1,4,requires_grad=True)
    loss=cortical_tversky(z,a,v,beta,b)
    assert torch.allclose(loss,cortical_tversky(z,b,v,beta,a))
    assert torch.allclose(cortical_tversky(z,a,v,beta,a),cortical_tversky(z,a,v,beta))
    assert abs(loss.item()-(1-(.375+1e-6)/((1-beta)*.75+beta*1.5+1e-6)))<1e-6
    loss.backward()
    assert torch.isfinite(z.grad).all() and not z.grad[...,3].any()
    assert z.grad[0,1,0,1]<0 and z.grad[0,1,0,2]>0


def test_increasing_beta_penalizes_undersegmentation():
    a=torch.tensor([[[1,1,0]]])
    v=torch.ones_like(a,dtype=torch.bool)
    z=torch.tensor([[[[0.,10.,10.]],[[10.,0.,0.]],[[0.,0.,0.]],[[0.,0.,0.]]]])
    losses=[cortical_tversky(z,a,v,b,a) for b in [.65,.8,.95]]
    assert losses[0]<losses[1]<losses[2]
