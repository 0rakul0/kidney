import cv2
import numpy as np
from src.segmentation.experiments.anatomical_multiatlas import make_donor, project, deform


def synthetic():
    k = np.zeros((100, 80), np.uint8)
    cv2.ellipse(k, (39, 49), (24, 42), 0, 0, 360, 1, -1)
    cv2.ellipse(k, (64, 48), (12, 20), 0, 0, 360, 0, -1)
    y = k.copy()
    # Explicitly separated irregular medullary regions and asymmetric CEC.
    for x, row in [(31, 28), (26, 48), (31, 69)]:
        cv2.ellipse(y, (x, row), (8, 10), 0, 0, 360, 2, -1)
    cv2.ellipse(y, (43, 48), (7, 19), 0, 0, 360, 3, -1)
    y *= k
    image = np.choose(y, [0, 90, 45, 180]).astype(np.uint8)
    return image, k.astype(bool), y


def test_matching_preserves_asymmetry_and_native_grid():
    image, k, y = synthetic()
    d = make_donor('a', 'e1', 0, image, k, (y, y))
    g, info = project(image, k, [d], k=1)
    assert g.shape == (5, *k.shape) and np.isfinite(g).all()
    assert not g[:, ~k].any()
    assert np.allclose(g[:3].sum(0)[g[4] > 1e-6], 1, atol=1e-5)
    pred = g[:3].argmax(0) + 1
    assert np.mean(pred[k] == y[k]) > .94
    assert info[0]['dice_after'] >= info[0]['dice_before']
    q, _ = project(np.rot90(image).copy(), np.rot90(k).copy(), [d], k=1)
    assert np.mean(np.abs(np.rot90(g[:3], axes=(1,2))-q[:3])) < .025


def test_donor_exclusion_and_no_multiple_frames_per_exam():
    image, k, y = synthetic()
    lib = [make_donor(str(i), exam, fold, image, k, (y, y))
           for i, (exam, fold) in enumerate([('e1',0), ('e1',0), ('e2',1), ('e3',2)])]
    _, info = project(image, k, lib, k=5, exclude_fold=1)
    assert {r['donor_exam'] for r in info} == {'e1','e3'}
    assert len(info) == 2
    _, info = project(image, k, lib, exclude_exam='e1')
    assert all(r['donor_exam'] != 'e1' for r in info)
    g, info = project(image, np.zeros_like(k), lib)
    assert not g.any() and not info


def test_deformation_never_degrades_capsule_overlap():
    image, k, y = synthetic()
    cap = k.astype(np.float32)
    shifted = np.roll(cap, 3, axis=1)
    votes = np.stack([shifted, shifted*0, shifted*0, shifted*0])
    _, result, before, after, _ = deform(cap, shifted, votes)
    assert after >= before and np.isfinite(result).all()
