"""Exploratory 2-D CEC topology cues, not labels of the physical scan plane."""
from collections import defaultdict
import cv2
import numpy as np

GROUPS = ('contained', 'peripheral', 'ambiguous')
RIM = .08
NEAR = .06
FAR = .12
MIN_KNOWN = .70
MIN_CEC = 16
MIN_EXAMS = 8
NEIGHBORS = 12
TEMPERATURE = .06


def describe(labels, capsule):
    """Measure native manual annotations. Class 0 inside capsule is unknown."""
    y, k = np.asarray(labels), np.asarray(capsule, bool)
    if y.ndim != 2 or y.shape != k.shape or not np.isin(y, [0, 1, 2, 3]).all():
        raise ValueError('Invalid reference geometry or labels')
    out = dict(group='ambiguous', complete=False, clipped=False, q05_depth=None,
               cec_near_fraction=None, cec_area_fraction=None, cec_enclosed_fraction=None,
               cortical_rim_fraction=None, known_rim_fraction=None)
    if k.sum() < 16:
        return out
    radius = np.sqrt(k.sum()/np.pi)
    depth = cv2.distanceTransform(np.pad(k.astype(np.uint8), 1), cv2.DIST_L2,
                                  cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]/radius
    # A single pixel rim is necessary at low native resolution.
    rim = k & (depth <= max(RIM, 1/radius + 1e-6))
    known = rim & (y > 0)
    cec = k & (y == 3)
    complete = all(np.any(k & (y == c)) for c in (1, 2, 3))
    clipped = bool(k[0].any() or k[-1].any() or k[:, 0].any() or k[:, -1].any())
    coverage = float(known.sum()/max(1, rim.sum()))
    out.update(complete=bool(complete), clipped=clipped,
               cec_area_fraction=float(cec.sum()/k.sum()),
               cortical_rim_fraction=float((rim & (y == 1)).sum()/known.sum()) if known.any() else None,
               known_rim_fraction=coverage)
    if not cec.any():
        return out
    # Four-connected complement of the eight-connected digital cortex.
    # No closing/dilation: an unannotated gap must not invent an enclosing ring.
    complement = np.pad(~(k & (y == 1)), 1, constant_values=True).astype(np.uint8)
    _, components = cv2.connectedComponents(complement, connectivity=4)
    enclosed = components[1:-1, 1:-1] != components[0, 0]
    q = float(np.quantile(depth[cec], .05))
    out.update(q05_depth=q, cec_near_fraction=float((depth[cec] <= NEAR).mean()),
               cec_enclosed_fraction=float(enclosed[cec].mean()))
    if complete and not clipped and cec.sum() >= MIN_CEC and coverage >= MIN_KNOWN:
        if q <= NEAR:
            out['group'] = 'peripheral'
        elif q >= FAR:
            out['group'] = 'contained'
    return out


def consensus(a, b=None):
    """Disagreement is explicit ambiguity; missing reader is not a negative vote."""
    if a not in GROUPS or (b is not None and b not in GROUPS):
        raise ValueError('Unknown topology group')
    return a if b is None or a == b else 'ambiguous'


def eligible(library, exam, fold=None):
    return [d for d in library if d.exam != exam and (fold is None or d.fold != fold)]


def prevalence(records):
    """Each exam has equal total weight, even if it contains several slices."""
    votes = defaultdict(list)
    for r in records:
        votes[r['exam']].append(np.eye(3)[GROUPS.index(r['group'])])
    if not votes:
        return np.array([0., 0., 1.])
    return np.mean([np.mean(v, axis=0) for v in votes.values()], axis=0)


def neighbor_weights(ranked):
    """Similarity-weighted mixture, one neighbor per exam, no calibrated pose probability."""
    best = {}
    for r in ranked:
        if not np.isfinite(r['score']):
            raise ValueError('Nonfinite similarity')
        old = best.get(r['exam'])
        if old is None or (r['score'], r['name']) > (old['score'], old['name']):
            best[r['exam']] = r
    selected = sorted(best.values(), key=lambda r: (r['score'], r['name']), reverse=True)[:NEIGHBORS]
    if len(selected) < 5:
        return np.array([0., 0., 1.]), []
    z = np.array([r['score'] for r in selected], dtype=float)
    w = np.exp((z-z.max())/TEMPERATURE)
    w /= w.sum()
    p = np.zeros(3)
    for r, weight in zip(selected, w):
        p[GROUPS.index(r['group'])] += weight
    return p, [dict(**r, weight=float(weight)) for r, weight in zip(selected, w)]


def mix(base, hypotheses, probabilities):
    """Mix joint tissue/support mass, then renormalize; missing groups fall back.

    The two geometry planes are preserved. No new label is imposed on a pixel.
    """
    base = np.asarray(base, np.float32)
    if base.ndim != 3 or base.shape[0] != 7 or not np.isfinite(base).all():
        raise ValueError('Expected seven finite planes')
    p = np.asarray(probabilities, float)
    if p.shape != (3,) or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError('Invalid mixture')
    p = p/p.sum()
    active = {key: hypotheses[key] for key in GROUPS[:2] if key in hypotheses}
    if not active or not any(p[GROUPS.index(key)] > 0 for key in active):
        return base.copy()
    generic = p[2] + sum(p[i] for i, key in enumerate(GROUPS[:2]) if key not in active)
    weighted = [(generic, base[:5])]+[(p[GROUPS.index(key)], np.asarray(g, np.float32))
                                     for key, g in active.items()]
    mass = np.zeros_like(base[:4])
    for w, g in weighted:
        if g.shape != base[:5].shape or not np.isfinite(g).all():
            raise ValueError('Incompatible hypothesis')
        mass += w*g[:4]*g[4:5]
    support = mass[:3].sum(0)
    out = base.copy()
    out[:4] = np.divide(mass, support[None], out=np.zeros_like(mass),
                        where=support[None] > 1e-6).clip(0, 1)
    out[4] = np.where(support > 1e-6, support, 0).clip(0, 1)
    return out


def uniform_weights(hypotheses):
    """Same available fields as adaptive mixture, without query-specific weights."""
    return np.array([float(key in hypotheses) for key in GROUPS[:2]]+[1.])
