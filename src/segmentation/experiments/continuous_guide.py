"""Continuous 2-D anatomy descriptors and exam-balanced retrieval (G6f.1/2)."""
from collections import defaultdict

import cv2
import numpy as np

FIELDS = ('cec_q05_depth', 'cec_area_fraction', 'cec_eccentricity',
          'cec_mean_depth', 'rim_cortex_lower', 'rim_cortex_upper',
          'cec_enclosure_lower', 'cec_enclosure_upper')
CORE = FIELDS[:3]
NEIGHBORS, TEMPERATURE, MIN_EXAMS = 12, .06, 5
ANATOMY_WEIGHT, SCALE_FLOOR = .20, .03
RIM = .08


def enclosed(barrier, cec):
    free = np.pad(~barrier, 1, constant_values=True).astype(np.uint8)
    _, components = cv2.connectedComponents(free, connectivity=4)
    return float((components[1:-1, 1:-1][cec] != components[0, 0]).mean())


def describe(labels, capsule):
    """Manual 2-D reference; label 0 inside the capsule is unknown.

    Bounds refer to digital annotation completion, not true clinical anatomy.
    """
    y, k = np.asarray(labels), np.asarray(capsule, bool)
    if y.ndim != 2 or y.shape != k.shape or not np.isin(y, [0, 1, 2, 3]).all():
        raise ValueError('Invalid labels/geometry')
    cec, cortex, unknown = k & (y == 3), k & (y == 1), k & (y == 0)
    if k.sum() < 16 or not all((k & (y == c)).any() for c in (1, 2, 3)):
        return None
    radius = np.sqrt(k.sum()/np.pi)
    depth = cv2.distanceTransform(np.pad(k.astype(np.uint8), 1), cv2.DIST_L2,
                                  cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]/radius
    rim = k & (depth <= max(RIM, 1/radius+1e-6))
    center = np.array(np.where(k)).mean(1)
    cec_center = np.array(np.where(cec)).mean(1)
    lower = enclosed(cortex, cec)
    upper = enclosed(cortex | unknown, cec)
    out = np.array([np.quantile(depth[cec], .05), cec.sum()/k.sum(),
                    np.linalg.norm(cec_center-center)/radius, depth[cec].mean(),
                    (rim & cortex).sum()/rim.sum(), (rim & (cortex | unknown)).sum()/rim.sum(),
                    lower, upper], dtype=np.float64)
    if not np.isfinite(out).all() or out[4] > out[5] or out[6] > out[7]:
        raise ValueError('Invalid continuous descriptors')
    return out


def reference(a, ca, b, cb, paired):
    first = describe(a, ca)
    second = describe(b, cb) if paired else None
    if first is None or (paired and second is None):
        raise ValueError('Incomplete reference unexpectedly marked eligible')
    if second is None:
        return first, first, None
    return (first+second)/2, first, second


def exam_statistics(records):
    """Equal total weight per eligible exam for mean and descriptor scale."""
    exams = defaultdict(list)
    for row in records:
        exams[row['exam']].append(row['vector'])
    if not exams:
        raise ValueError('No eligible training descriptors')
    values = np.stack([np.mean(exams[e], axis=0) for e in sorted(exams)])
    if values.shape[1:] != (len(FIELDS),) or not np.isfinite(values).all():
        raise ValueError('Invalid eligible descriptors')
    scale = np.maximum(np.quantile(values, .75, axis=0)-np.quantile(values, .25, axis=0), SCALE_FLOOR)
    return values.mean(0), scale, values.std(0)


def eligible(records, exam, fold):
    return [r for r in records if r['exam'] != exam and (fold is None or r['fold'] != fold)]


def unique_best(records, key='score'):
    best = {}
    for r in records:
        if not np.isfinite(r[key]):
            raise ValueError('Nonfinite similarity')
        prev = best.get(r['exam'])
        if prev is None or (r[key],r['name']) > (prev[key],prev['name']):
            best[r['exam']] = r
    return sorted(best.values(), key=lambda r:(r[key],r['name']), reverse=True)


def estimate(records, ranked):
    """Return query estimate, eligible-exam prior, IQR, spread and neighbors.

    Spread is descriptive neighbor dispersion, NOT a calibrated interval.
    All records and scores must come from the eligible training library.
    """
    prior, scale, prior_sd = exam_statistics(records)
    names = {r['name']:r for r in records}
    if len(names) != len(records):
        raise ValueError('Duplicate donor name')
    seen = set()
    for r in ranked:
        if r['name'] not in names or r['name'] in seen or r['exam'] != names[r['name']]['exam']:
            raise ValueError('Unexpected ranked donor')
        seen.add(r['name'])
    selected = unique_best(ranked)[:NEIGHBORS]
    if len(selected) < MIN_EXAMS:
        return prior.copy(), prior, scale, prior_sd, [], False
    values = np.stack([names[r['name']]['vector'] for r in selected])
    s = np.array([r['score'] for r in selected], dtype=float)
    weights = np.exp((s-s.max())/TEMPERATURE)
    weights /= weights.sum()
    pred = weights @ values
    spread = np.sqrt(weights @ (values-pred)**2)
    return pred, prior, scale, spread, [dict(**r, weight=float(w)) for r,w in zip(selected,weights)], True


def rerank(ranked, records, target, scale, active=True, k=3):
    """Same k/exam budget as G3b. Only selection changes; registration is unchanged."""
    names = {r['name']:r for r in records}
    target, scale = np.asarray(target), np.asarray(scale)
    if target.shape != (len(FIELDS),) or scale.shape != target.shape or not np.isfinite(target).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid target/scale')
    rows=[]
    for r in ranked:
        donor=names[r['name']]
        if donor['exam'] != r['exam']:
            raise ValueError('Donor exam mismatch')
        diff=(donor['vector'][:len(CORE)]-target[:len(CORE)])/scale[:len(CORE)]
        anatomy=float(np.exp(-.5*np.mean(diff**2)))
        score=(1-ANATOMY_WEIGHT)*r['score']+ANATOMY_WEIGHT*anatomy if active else r['score']
        rows.append(dict(**r, anatomy_similarity=anatomy, selection_score=float(score)))
    return unique_best(rows,'selection_score')[:k]
