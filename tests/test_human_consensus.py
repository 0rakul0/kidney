import torch
import numpy as np
from src.segmentation.experiments import human_consensus as h
from src.segmentation.experiments import train_oof_resolutions as o


def test_matching_readers_reproduce_control():
    z=torch.randn(2,4,3,5)
    a=torch.randint(0,4,(2,3,5))
    v=torch.rand_like(a.float())>.4
    for mode in ('soft','agreement'):
        assert torch.allclose(h.human_dice(z,a,a,v,mode),o.masked_dice(z,a,v))


def test_disagreement_symmetric_and_masked():
    a=torch.tensor([[[1,2,3,0,0]]])
    b=torch.tensor([[[1,2,3,1,3]]])
    v=torch.tensor([[[True,True,True,True,False]]])
    z=torch.zeros(1,4,1,5,requires_grad=True)
    loss=h.human_dice(z,a,b,v,'soft')
    assert torch.allclose(loss,h.human_dice(z,b,a,v,'soft'))
    assert abs(loss.item()-(1-(.75/2.5+.25+.25)/3))<1e-5
    loss.backward()
    assert not z.grad[...,4].any() and z.grad[...,3].any()
    z.grad=None
    h.human_dice(z,a,b,v,'agreement').backward()
    assert not z.grad[...,3:].any()


def test_flip_before_padding():
    y=torch.tensor([[1,0,3],[0,2,1]])
    actual=h.pack([y],(1,4,6),True,'cpu')
    assert torch.equal(actual[0,:2,:3],y.flip(1))
    assert not actual[0,2:].any() and not actual[0,:,3:].any()


def test_soft_overlap_with_half_votes():
    a=np.array([[1,2,3,0]])
    b=np.array([[1,2,3,1]])
    scores=h.score_pair(a,a,b)
    assert scores['cortex_iou']==2/3 and scores['cortex_dice']==.8
    assert scores['medulla_iou']==1 and scores['central_echo_complex_dice']==1
