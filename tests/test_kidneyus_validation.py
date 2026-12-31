import math
import numpy as np
import pytest

from src.segmentation.experiments.kidneyus_validation import REGIONS, aggregate, binary_scores


def example(name, p, t):
    scores = binary_scores(np.array([p], bool), np.array([t], bool))
    return dict(filename=name, **{f"{r}_{k}": v for r in REGIONS for k, v in scores.items()})


def test_macro_not_pooled_or_converted_mean():
    a = example("a", [1], [1])
    b = example("b", [1, 1, 0, 0], [0, 1, 1, 0])
    out = aggregate([a, b], {"a", "b"})
    assert out["cortex_dice"] == pytest.approx(.75)
    assert out["cortex_iou"] == pytest.approx(2/3)
    assert out["kidneyus4_dice"] == out["internal3_dice"]


def test_four_classes_and_three_internal():
    a = example("a", [1], [1])
    a.update(capsule_dice=0., capsule_iou=0.)
    out = aggregate([a], {"a"})
    assert out["kidneyus4_dice"] == .75
    assert out["internal3_dice"] == 1.
    with pytest.raises(ValueError):
        aggregate([a, a], {"a", "b"})
    a["cortex_iou"] = .1
    with pytest.raises(ValueError):
        aggregate([a], {"a"})


def test_empty_masks_and_missing_annotations():
    empty = np.zeros((2, 2), bool)
    s = binary_scores(empty, empty)
    assert s["dice"] == 1 and math.isnan(s["iou"])
    assert binary_scores(empty, ~empty) == {"dice": 0., "iou": 0.}
    with pytest.raises(ValueError):
        binary_scores(empty, np.full((2, 2), -1))
    with pytest.raises(ValueError):
        aggregate([example("a", [0], [0])], {"a"})
