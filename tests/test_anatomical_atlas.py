"""Synthetic geometry and router regression tests; no clinical files required."""
import numpy as np
import cv2
import torch
from torch import nn
from src.segmentation.experiments.anatomical_atlas import Example, crossfit, project
from src.segmentation.experiments.anatomical_router import AtlasGuided, pack, router_bias


def sample():
    k = np.zeros((100, 80), np.uint8)
    cv2.ellipse(k, (39, 49), (24, 42), 0, 0, 360, 1, -1)
    cv2.ellipse(k, (64, 48), (12, 20), 0, 0, 360, 0, -1)
    inner = cv2.erode(k, np.ones((9, 9), np.uint8))
    center = np.zeros_like(k)
    cv2.ellipse(center, (41, 49), (8, 21), 0, 0, 360, 1, -1)
    a = k.copy()
    a[inner > 0] = 2
    a[(center > 0) & (inner > 0)] = 3
    return k.astype(bool), a


def test_atlas_crossfit_and_native_shape():
    k, a = sample()
    examples = [Example(str(i), i % 3, k, (a, a)) for i in range(9)]
    bank = crossfit(examples)
    assert int(bank["all"]["all"]["exams"]) == 9
    assert int(bank[0]["all"]["exams"]) == 6
    g = project(k, bank["all"])
    assert g.shape == (5, *k.shape)
    assert np.isfinite(g).all()
    assert not g[:, ~k].any()
    assert np.allclose(g[:3].sum(0)[g[4] > 1e-6], 1, atol=1e-5)
    assert not project(np.zeros_like(k), bank["all"]).any()
    rot = np.rot90(k).copy()
    q = project(rot, bank["all"])
    assert q.shape == (5, *rot.shape)
    assert np.allclose(np.rot90(g, axes=(1,2)), q, atol=.12)


def test_held_out_labels_do_not_change_fold_atlas():
    k, a = sample()
    examples = [Example(str(i), i % 3, k, (a, a)) for i in range(9)]
    old = crossfit(examples)
    altered = a.copy()
    altered[a == 1] = 2
    altered[a == 2] = 1
    changed = [Example(e.exam, e.fold, k, (altered, altered)) if e.fold == 0 else e
               for e in examples]
    new = crossfit(changed)
    np.testing.assert_array_equal(old[0]["all"]["tissue"], new[0]["all"]["tissue"])


def test_router_neutral_and_supported():
    logits = torch.randn(1, 4, 2, 3, requires_grad=True)
    g = torch.zeros(1, 5, 13, 19)
    assert torch.equal(router_bias(g, logits, .5), torch.zeros_like(logits))
    g[:, 0] = 1
    g[:, 4] = 1
    delta = router_bias(g, logits, .5)
    assert torch.all(delta[:, 0] > delta[:, 1])
    z = (logits + delta).softmax(1)
    z[:, 0].mean().backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(pack([g[0]], (13,19), "cpu", True), g.flip(-1))


class Dummy(nn.Module):
    arm = 8
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.router = nn.Conv2d(3, 4, 1)
    def forward(self, x, sizes, return_aux=False):
        z = self.encoder.router(torch.nn.functional.avg_pool2d(x, 8, 8))
        return (z, {}) if return_aux else z


def test_wrapper_preserves_weights_and_removes_hook():
    x = torch.ones(1, 3, 16, 24)
    base = Dummy().eval()
    net = AtlasGuided(base, {}, .5).eval()
    expected = base(x, [(16,24)])
    guide = torch.zeros(1,5,16,24)
    torch.testing.assert_close(net(x, guide=guide), expected, rtol=0, atol=0)
    guide[:,0] = guide[:,4] = 1
    assert not torch.equal(net(x, guide=guide), expected)
    torch.testing.assert_close(base(x, [(16,24)]), expected, rtol=0, atol=0)
    assert not base.encoder.router._forward_hooks
