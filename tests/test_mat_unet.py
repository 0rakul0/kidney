import numpy as np
import pytest
import torch

from src.segmentation.experiments.mat_unet import MATUNet, objective
from src.segmentation.experiments.mat_unet_train import KEYS, predict, sample
from src.segmentation.experiments.mat_unet_compare import paired


def test_network_and_gradient():
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        net = MATUNet()
        x = torch.rand(2, 1, 32, 48)
        z = net(x)
        assert z.shape == (2, 4, 32, 48)
        y = torch.randint(4, (2, 32, 48))
        loss = objective(z, y, y.flip(-1))
        loss.backward()
        for layer in [*net.bottom.branches, net.gate.gate[0][0], net.head]:
            assert torch.isfinite(layer.weight.grad).all()
            assert layer.weight.grad.abs().sum() > 0
        with pytest.raises(ValueError):
            net(x[:, :, :-1])
    finally:
        torch.set_num_threads(original)


def test_native_tiling_and_padding():
    class Pixel(torch.nn.Module):
        def forward(self, x):
            return torch.cat([1-x, x, x*0, x*0], 1)
    image = np.random.default_rng(42).integers(0, 256, (337, 1107), dtype=np.uint8)
    assert np.array_equal(predict(Pixel(), image, "cpu"), image > 127)


def test_augmentation_and_a2():
    a = np.zeros((600, 600), np.uint8)
    b = a.copy()
    b[100:400] = 3
    case = (None, a, a, b)
    im, u, v = sample(case, np.random.default_rng(42), False)
    im2, p, q = sample(case, np.random.default_rng(42), True)
    assert im.shape == (512, 512) and np.array_equal(im, im2)
    assert not u.any() and set(np.unique(v)) == {0, 3}
    assert np.array_equal(v, p) and np.array_equal(p, q)


def test_pairing_requires_same_exams_and_unique_images():
    row = dict(reference="A1_50", filename="x", exam="e", **dict.fromkeys(KEYS, .6))
    assert len(list(paired([row], [row]))) == len(KEYS)
    for bad in [[dict(row, exam="f")], [row, row], [dict(row, cortex_dice=float("nan"))]]:
        with pytest.raises(ValueError):
            list(paired([row], bad))
