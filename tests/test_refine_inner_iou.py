import numpy as np
import torch

from src.segmentation.experiments.refine_inner_iou import distances, losses, prepare, restore


def test_boundary_direction_and_missing_class():
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[3:9, 3:9] = 1
    d = distances(mask)
    assert d[0, 5, 5] < 0 < d[0, 1, 1]
    assert not d[1:].any()


def test_correct_predictions_reduce_all_objectives():
    mask = np.arange(64, dtype=np.uint8).reshape(8, 8) % 4
    truth = torch.tensor(mask[None], dtype=torch.long)
    sdf = torch.from_numpy(distances(mask)[None])
    good = torch.nn.functional.one_hot(truth, 4).permute(0, 3, 1, 2).float() * 6
    bad = good.roll(1, dims=1).requires_grad_()
    error = losses(bad, truth, sdf)
    assert torch.all(losses(good, truth, sdf) < error)
    error[-1].backward()
    assert torch.isfinite(bad.grad).all()
    assert bad.grad.abs().sum() > 0


def test_empty_capsule_keeps_full_reference_for_scoring():
    image = np.zeros((15, 20), dtype=np.uint8)
    truth = np.ones_like(image)
    channels, target, sdf, crop = prepare(image, image, truth, 16)
    assert not target.any() and not sdf.any() and not channels[2].any()
    result = restore(np.ones((4, 16, 16), dtype=np.float32), truth, image, crop)
    assert truth.all() and not result.any()


def test_restoration_masks_outside_and_preserves_geometry():
    truth = np.zeros((50, 80), dtype=np.uint8)
    kidney = truth.copy()
    kidney[10:30, 10:60] = 1
    channels, _, _, crop = prepare(truth, kidney, truth, 32)
    assert channels.shape == (3, 32, 32)
    p = np.zeros((4, 32, 32), dtype=np.float32)
    p[2] = 1
    assert np.array_equal(restore(p, truth, kidney, crop), 2 * kidney)
