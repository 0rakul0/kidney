"""Local multi-atlas selection and bounded contour registration on native ROIs.

Only training annotations enter the donor library. The query is image + predicted
capsule; no query annotation or clinical diagnosis is used. Labels 1/2/3 follow
our local cortex/medulla/CEC convention, and 0 inside the capsule is unknown.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from .anatomical_atlas import pose, warp, dice

SIDE = 160


@dataclass
class Donor:
    name: str
    exam: str
    fold: int
    ratio: float
    capsule: np.ndarray
    image: np.ndarray
    votes: np.ndarray  # cortex, medulla, CEC, internal interfaces


def view(image, capsule, matrix, side):
    """Contrast-normalized low-frequency image used only for donor selection."""
    k = np.asarray(capsule, bool)
    a = np.asarray(image, np.float32)
    if a.shape != k.shape:
        raise ValueError("Image/capsule geometry mismatch")
    cap = warp(k, matrix, (side, side), True)
    lo, hi = np.percentile(a[k], [5, 95])
    normalized = np.clip((a - lo) / max(1., hi - lo), 0, 1) * k
    mass = warp(normalized, matrix, (side, side))
    smooth = lambda x: cv2.GaussianBlur(x, (0, 0), 2.)
    texture = smooth(mass) / np.maximum(smooth(warp(k, matrix, (side, side))), 1e-5)
    return cap.astype(np.float32), texture.astype(np.float32)


def make_donor(name, exam, fold, image, capsule, readers, side=SIDE):
    k = np.asarray(capsule, bool)
    p = pose(k, side)
    if p is None:
        return None
    ratio, matrices = p
    t = matrices[0]
    cap, texture = view(image, k, t, side)
    valid = [np.asarray(a) for a in readers if a.shape == k.shape and
             all(np.any(a == c) for c in (1, 2, 3))]
    if not valid:
        return None
    votes = np.zeros((4, side, side), np.float32)
    for a in valid:
        y = warp(a, t, (side, side), True).astype(np.uint8)
        known = (y > 0) & (cap > .5)
        for c in range(1, 4):
            votes[c - 1] += (y == c) & known
        edge = np.zeros_like(known)
        for axis in (0, 1):
            left = [slice(None)] * 2
            right = left.copy()
            left[axis], right[axis] = slice(None, -1), slice(1, None)
            left, right = tuple(left), tuple(right)
            diff = known[left] & known[right] & (y[left] != y[right])
            edge[left] |= diff
            edge[right] |= diff
        # A soft-width interface band, not a clinically measured thickness.
        edge = cv2.GaussianBlur(cv2.dilate(edge.astype(np.float32),
                                  np.ones((3, 3), np.uint8)), (0, 0), .8)
        votes[3] += edge * known
    return Donor(name, exam, int(fold), ratio, cap, texture, votes / len(valid))


def orient(a, sign):
    # Same four reflections as pose(); the last axes are the canonical grid.
    if sign & 1:
        a = np.flip(a, axis=-1)
    if sign & 2:
        a = np.flip(a, axis=-2)
    return a


def similarity(cap, tex, ratio, donor, sign):
    k = orient(donor.capsule, sign)
    overlap = (cap > .5) & (k > .5)
    shape = dice(cap, k)
    visual = .5
    if overlap.sum() >= 32:
        x, y = tex[overlap], orient(donor.image, sign)[overlap]
        x, y = x - x.mean(), y - y.mean()
        den = float(np.linalg.norm(x) * np.linalg.norm(y))
        if den > 1e-5:
            visual = float(np.clip((1 + np.dot(x, y) / den) / 2, 0, 1))
    aspect = float(np.exp(-abs(np.log(ratio / donor.ratio))))
    return .65 * shape + .20 * visual + .15 * aspect, shape, visual


def distance_image(k):
    k = np.ascontiguousarray(k > .5, dtype=np.uint8)
    signed = cv2.distanceTransform(k, cv2.DIST_L2, 5) - cv2.distanceTransform(1-k, cv2.DIST_L2, 5)
    return np.uint8(np.clip((signed + 24) / 48, 0, 1) * 255)


def deform(cap, donor_cap, votes, max_displacement=12.):
    """Estimate query-to-donor displacement from capsule distance images only.

    Reject folding and accept a deformation only if capsule Dice increases.
    This is a bounded 2-D warp, not evidence that internal structures are correct.
    """
    initial = dice(cap, donor_cap)
    a, b = distance_image(cap), distance_image(donor_cap)
    f = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 21, 5, 7, 1.5, 0)
    f = cv2.GaussianBlur(f, (0, 0), 3.)
    if not np.isfinite(f).all():
        return donor_cap, votes, initial, initial, False
    norm = np.linalg.norm(f, axis=2)
    f *= np.minimum(1., max_displacement / np.maximum(norm, 1e-6))[..., None]
    yy, xx = np.mgrid[:cap.shape[0], :cap.shape[1]].astype(np.float32)
    for scale in (1., .5, .25):
        dx, dy = f[..., 0] * scale, f[..., 1] * scale
        dx_y, dx_x = np.gradient(dx)
        dy_y, dy_x = np.gradient(dy)
        jac = (1 + dx_x) * (1 + dy_y) - dx_y * dy_x
        if jac.min() <= .2:
            continue
        mx, my = xx + dx, yy + dy
        def remap(a, method):
            return cv2.remap(np.ascontiguousarray(a, dtype=np.float32), mx, my,
                             method, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        candidate = remap(donor_cap, cv2.INTER_NEAREST)
        score = dice(cap, candidate)
        if score > initial + .002:
            moved = np.stack([remap(v, cv2.INTER_LINEAR) for v in votes]) * candidate
            return candidate, moved, initial, score, True
    return donor_cap, votes, initial, initial, False


def project(image, capsule, library, k=3, exclude_fold=None, exclude_exam=None,
            deformable=True):
    """Five native planes: three tissues, interfaces, and spatial support.

    Each exam supplies at most one donor. During training exclude the entire
    target fold. On validation use only the training library.
    """
    if k < 1:
        raise ValueError("k must be positive")
    mask = np.asarray(capsule, bool)
    if not library:
        raise ValueError("Empty training donor library")
    side = library[0].capsule.shape[0]
    p = pose(mask, side)
    result = np.zeros((5, *mask.shape), np.float32)
    if p is None:
        return result, []
    ratio, matrices = p
    t = matrices[0]
    cap, tex = view(image, mask, t, side)
    best = {}
    for donor in library:
        if donor.exam == exclude_exam or donor.fold == exclude_fold:
            continue
        ranks = sorted([(similarity(cap, tex, ratio, donor, sign), sign)
                        for sign in range(4)], reverse=True)
        (score, shape, visual), sign = ranks[0]
        margin = score - ranks[1][0][0]
        item = (score, donor.name, sign, shape, visual, margin, donor)
        if donor.exam not in best or item[:2] > best[donor.exam][:2]:
            best[donor.exam] = item
    selected = sorted(best.values(), key=lambda x: x[:2], reverse=True)[:k]
    if not selected:
        return result, []
    scores = np.array([s[0] for s in selected])
    weights = np.exp((scores - scores.max()) / .04)
    weights /= weights.sum()
    acc = np.zeros((4, side, side), np.float32)
    info = []
    for w, (score, name, sign, shape, visual, margin, donor) in zip(weights, selected):
        dk = orient(donor.capsule, sign).copy()
        votes = orient(donor.votes, sign).copy()
        before = after = shape
        moved = False
        if deformable:
            dk, votes, before, after, moved = deform(cap, dk, votes)
        # Reduce influence when orientation is ambiguous or the query is round.
        reliability = (.65 + .35 * min(1., margin / .04)) * (.5 + .5 * min(1., (ratio-1)/.25))
        weight = float(w * score * after * reliability)
        acc += weight * votes * cap
        info.append(dict(donor=name, donor_exam=donor.exam, donor_fold=donor.fold,
                         sign=sign, similarity=float(score), visual=float(visual),
                         orientation_margin=float(margin), dice_before=float(before),
                         dice_after=float(after), deformed=int(moved), weight=float(w)))
    inv = cv2.invertAffineTransform(t)
    native = np.stack([warp(a, inv, mask.shape) for a in acc]) * mask
    mass = native[:3].sum(0)
    result[:4] = np.divide(native, mass[None], out=np.zeros_like(native),
                           where=mass[None] > 1e-6).clip(0, 1)
    result[4] = mass.clip(0, 1)
    return result, info
