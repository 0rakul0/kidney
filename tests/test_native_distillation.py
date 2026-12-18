import cv2
import numpy as np
import torch

from curadoria_web.inference import InferenceService
from src.segmentation.experiments import distill_native_inner as native
from src.segmentation.experiments import train_oof_resolutions as oof


def test_native_training_does_not_resize(monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("resampling not allowed")
    monkeypatch.setattr(cv2, "resize", forbid)
    img = np.arange(31 * 47, dtype=np.uint8).reshape(31, 47)
    kidney = np.zeros_like(img, dtype=bool)
    kidney[:, 5:25] = True
    case = ({}, img, kidney, np.zeros_like(img), np.s_[:, :])
    data = oof.preprocess(case, 0)
    def verify(t):
        assert t.shape == (1, 3, 32, 48)
        assert torch.allclose(t[0, :, :31, :47], data[:3].float()/255)
        assert not t[:, :, 31:, :].any() and not t[:, :, :, 47:].any()
        return torch.cat((t, t[:, :1]), dim=1)
    p = InferenceService._inner_probabilities(img, kidney, dict(
        torch=torch,device="cpu",inner_size=None,inner=verify))
    assert p.shape == (4,31,47)
    assert np.allclose(p.sum(0), 1)
    restored = native.full_labels(torch.from_numpy(p), case)
    assert not restored[~kidney].any()


def test_legacy_square_checkpoint_restores_original_dimensions():
    def verify(t):
        assert t.shape == (1,3,256,256)
        return torch.zeros(1,4,256,256)
    image = np.zeros((37,59),np.uint8)
    p = InferenceService._inner_probabilities(image,image,dict(
        torch=torch,device="cpu",inner_size=256,inner=verify))
    assert p.shape == (4,37,59)
    assert np.allclose(p,.25)


def test_kd_ignores_padding_and_matches_horizontal_augmentation():
    p = torch.rand(4,5,6).softmax(0)
    valid = torch.zeros(1,7,8,dtype=torch.bool)
    valid[:,:5,:6] = True
    target = native.batch_targets([p],valid,True)
    assert torch.equal(target[0,:,:5,:6],p.half().flip(2))
    z = torch.randn(1,4,7,8,requires_grad=True)
    loss = native.masked_kd(z,target,valid)
    expected = native.multiclass_distillation_loss(z[:,:,:5,:6],target[:,:,:5,:6].float(),2.)
    assert torch.allclose(loss,expected)
    loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum()>0
    assert not z.grad[:,:,5:,:].any() and not z.grad[:,:,:,6:].any()


def test_outside_kidney_is_background():
    k = torch.eye(8,dtype=torch.bool)
    p = torch.rand(4,8,8).softmax(0)
    pred = native.hard_mask(p,k)
    assert torch.allclose(pred[:,k],p[:,k])
    assert not pred[1:,~k].any() and (pred[0,~k]==1).all()
    assert torch.allclose(pred.sum(0),torch.ones(8,8))
