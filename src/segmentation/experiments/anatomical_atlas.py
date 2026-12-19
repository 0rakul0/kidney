"""Training-only renal spatial priors on an unmodified native image grid.

Internal experiment labels: 0 unknown/background, 1 cortex, 2 medulla, 3 CEC.
The atlas uses the predicted capsule for geometry, never internal test labels.
"""
from dataclasses import dataclass
from collections import Counter
import cv2
import numpy as np

SIDE = 160
MIN_EXAMS = 8
RATIO = 1.35


@dataclass
class Example:
    exam: str
    fold: int
    capsule: np.ndarray
    readers: tuple


def pose(mask, side=SIDE):
    """Four sign/reflection hypotheses; native pixel -> canonical pixel."""
    y, x = np.where(mask)
    if len(x) < 16:
        return None
    pts = np.column_stack((x, y)).astype(np.float64)
    center = pts.mean(0)
    vals, vec = np.linalg.eigh(np.cov(pts, rowvar=False))
    if vals[0] <= 1e-6:
        return None
    ratio = float(np.sqrt(vals[1] / vals[0]))
    basis = vec.T  # minor horizontal, major vertical; signs are ambiguous
    q = (pts - center) @ basis.T
    low, high = q.min(0), q.max(0)
    extent = high - low
    if min(extent) < 3:
        return None
    mid = (low + high) / 2
    scale = .80 * (side - 1) / extent
    transforms = []
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        s = np.array([sx, sy]) * scale
        linear = s[:, None] * basis
        offset = (side - 1) / 2 - s * mid - linear @ center
        transforms.append(np.column_stack((linear, offset)))
    return ratio, transforms


def warp(a, matrix, shape, nearest=False):
    return cv2.warpAffine(a.astype(np.float32), matrix, shape[::-1],
                          flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def dice(a, b):
    return float(2 * (a * b).sum() / max(1e-8, a.sum() + b.sum()))


def weights(scores, temperature=.035):
    z = (np.asarray(scores, dtype=np.float64) - max(scores)) / temperature
    z = np.exp(z)
    return z / z.sum()


def cohort(ratio):
    # Shape cohorts, NOT a claim that an elongated mask is a longitudinal view.
    return "elongated" if ratio >= RATIO else "compact"


def canonical(example, side):
    k = np.asarray(example.capsule, dtype=bool)
    p = pose(k, side)
    if p is None:
        return None
    ratio, transforms = p
    # A reader with a missing region is not an all-negative reader.
    # Unknown pixels (0) inside the kidney have no negative vote.
    readers = [np.asarray(a) for a in example.readers
               if a.shape == k.shape and all(np.any(a == c) for c in (1, 2, 3))]
    if not readers:
        return None
    maps = []
    for t in transforms:
        cap = warp(k, t, (side, side), True)
        votes = np.zeros((4, side, side), np.float32)
        for a in readers:
            label = warp(a, t, (side, side), True).astype(np.uint8)
            known = (label > 0) & (cap > 0)
            for c in (1, 2, 3):
                votes[c - 1] += (label == c) & known
            # Only interfaces between annotated tissues; unknown is not an edge.
            edge = np.zeros_like(known)
            for dy, dx in ((1, 0), (0, 1)):
                s1 = (slice(None, -1), slice(None)) if dy else (slice(None), slice(None, -1))
                s2 = (slice(1, None), slice(None)) if dy else (slice(None), slice(1, None))
                different = known[s1] & known[s2] & (label[s1] != label[s2])
                edge[s1] |= different
                edge[s2] |= different
            votes[3] += edge
        maps.append((cap, votes / len(readers)))
    return example.exam, example.fold, ratio, maps


def fit_group(records, side):
    """Soft orientation matching and equal total weight per exam."""
    counts = Counter(r[0] for r in records)
    # Pick a deterministic shape anchor, favouring a clear asymmetry.
    anchor = max(records, key=lambda r: (1 - min(dice(r[3][0][0], p[0])
                                                  for p in r[3][1:]), r[0]))[3][0][0]
    template = anchor.copy()
    for _ in range(3):
        shape = np.zeros((side, side), np.float32)
        total = np.zeros((4, side, side), np.float32)
        for exam, _, _, hypotheses in records:
            w = weights([dice(cap, template) for cap, _ in hypotheses]) / counts[exam]
            for prob, (cap, votes) in zip(w, hypotheses):
                shape += prob * cap
                total += prob * votes
        template = shape / len(counts)
    observed = total[:3].sum(0)
    tissue = np.divide(total[:3], observed[None], out=np.zeros_like(total[:3]),
                       where=observed[None] > 1e-6)
    edge = np.divide(total[3], observed, out=np.zeros_like(observed), where=observed > 1e-6)
    coverage = np.divide(observed, shape, out=np.zeros_like(observed), where=shape > 1e-6)
    return dict(shape=template, tissue=tissue, edge=edge.clip(0, 1),
                coverage=coverage.clip(0, 1), exams=len(counts))


def fit(records, side=SIDE):
    if len({r[0] for r in records}) < 2:
        raise ValueError("At least two independent training exams are required")
    groups = {"all": fit_group(records, side)}
    for key in ("compact", "elongated"):
        subset = [r for r in records if cohort(r[2]) == key]
        if len({r[0] for r in subset}) >= MIN_EXAMS:
            groups[key] = fit_group(subset, side)
    return groups


def crossfit(examples, side=SIDE):
    """Fold-specific training atlas and one full-training atlas for inference."""
    assignments = {}
    for e in examples:
        if assignments.setdefault(e.exam, e.fold) != e.fold:
            raise ValueError("Exam crosses atlas folds")
    # Build each subset independently to prevent target/self contribution.
    records = [r for e in examples if (r := canonical(e, side)) is not None]
    folds = sorted(set(assignments.values()))
    if len(folds) < 2:
        raise ValueError("At least two exam-level folds are required")
    bank = {"all": fit(records, side)}
    for fold in folds:
        bank[fold] = fit([r for r in records if r[1] != fold], side)
    return bank


def project(capsule, atlas):
    """Return cortex, medulla, CEC, edge, confidence on the original crop."""
    k = np.asarray(capsule, dtype=bool)
    side = atlas["all"]["shape"].shape[0]
    p = pose(k, side)
    result = np.zeros((5, *k.shape), np.float32)
    if p is None:
        return result
    ratio, matrices = p
    group = atlas.get(cohort(ratio), atlas["all"])
    caps = [warp(k, t, (side, side), True) for t in matrices]
    scores = [dice(c, group["shape"]) for c in caps]
    # Average plausible sign hypotheses, do not invent superior/inferior poles.
    # Near-circular masks have an unstable principal axis, so reduce confidence.
    reliability = float(np.clip((ratio - 1) / .25, 0, 1))
    for w, score, matrix in zip(weights(scores), scores, matrices):
        inv = cv2.invertAffineTransform(matrix)
        support = group["coverage"] * group["shape"]
        c = warp(support, inv, k.shape).clip(0, 1) * score * reliability * k
        for j, field in enumerate((*group["tissue"], group["edge"])):
            # Interpolate joint mass, not unsupported probabilities.
            mass = warp(field * support, inv, k.shape)
            result[j] += w * score * reliability * mass * k
        result[4] += w * c
    valid = result[4] > 1e-6
    result[:4] = np.divide(result[:4], result[4:5], out=np.zeros_like(result[:4]),
                           where=valid[None]).clip(0, 1)
    mass = result[:3].sum(0)
    result[:3] = np.divide(result[:3], mass[None], out=np.zeros_like(result[:3]),
                           where=mass[None] > 1e-6)
    result[4] = np.where(mass > 1e-6, result[4], 0).clip(0, 1)
    return result


def save(path, atlas):
    np.savez_compressed(path, **{f"{g}__{k}": v for g, data in atlas.items()
                                 for k, v in data.items()})


def load(path):
    atlas = {}
    with np.load(path, allow_pickle=False) as f:
        for key in f.files:
            g, k = key.split("__")
            atlas.setdefault(g, {})[k] = f[key]
    if "all" not in atlas:
        raise ValueError("Missing fallback atlas")
    return atlas
