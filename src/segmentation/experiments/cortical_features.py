"""H1: fixed-scale descriptors on the original 2-D cortical ROI only."""
import numpy as np
from scipy.ndimage import binary_erosion

LEVELS = 32
MIN_PIXELS = 32
MIN_PAIRS = 32
FIELDS = ('area_px', 'mean_gray', 'median_gray', 'std_gray', 'iqr_gray',
          'p10_gray', 'p90_gray', 'entropy_bits', 'glcm_contrast', 'glcm_homogeneity', 'glcm_energy')


def texture(image, mask):
    """Symmetric pooled cooccurrence; distance 1 pixel, four directions, bins 0..31."""
    q = image.astype(np.int32) // 8
    counts = np.zeros((LEVELS, LEVELS), np.int64)
    n = 0
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        h, w = image.shape
        if h <= dy or w <= abs(dx):
            continue
        a = (slice(0, h-dy), slice(max(0, -dx), min(w, w-dx)))
        b = (slice(dy, h), slice(max(0, dx), min(w, w+dx)))
        good = mask[a] & mask[b]
        x, y = q[a][good], q[b][good]
        k = np.bincount(x * LEVELS + y, minlength=LEVELS**2).reshape(LEVELS, LEVELS)
        counts += k + k.T
        n += len(x)
    if n < MIN_PAIRS:
        return dict(n_pairs=n, glcm_contrast=None, glcm_homogeneity=None, glcm_energy=None)
    p = counts / counts.sum()
    d = np.arange(LEVELS)[:, None] - np.arange(LEVELS)[None, :]
    return dict(n_pairs=n, glcm_contrast=float((p*d*d).sum()),
                glcm_homogeneity=float((p/(1+d*d)).sum()), glcm_energy=float((p*p).sum()))


def describe(image, mask, erosion=0):
    image, mask = np.asarray(image), np.asarray(mask)
    if (image.ndim != 2 or image.dtype != np.uint8 or mask.shape != image.shape
            or mask.dtype != np.bool_ or erosion not in (0, 1)):
        raise ValueError('Expected original 8-bit grayscale and aligned boolean ROI')
    roi = binary_erosion(mask, structure=np.ones((3, 3), bool), border_value=0) if erosion else mask
    n = int(roi.sum())
    result = dict.fromkeys(FIELDS)
    result.update(area_px=n, n_pairs=0, roi_valid=n >= MIN_PIXELS)
    if n < MIN_PIXELS:
        return result
    v = image[roi].astype(float)
    p10, q1, median, q3, p90 = np.percentile(v, (10, 25, 50, 75, 90))
    hist = np.bincount(image[roi] // 8, minlength=LEVELS) / n
    nonzero = hist[hist > 0]
    result.update(mean_gray=float(v.mean()), median_gray=float(median), std_gray=float(v.std()),
                  iqr_gray=float(q3-q1), p10_gray=float(p10), p90_gray=float(p90),
                  entropy_bits=float(-(nonzero*np.log2(nonzero)).sum()), **texture(image, roi))
    return result


def pair_error(pred, ref):
    """None denotes unavailable, never zero. Area is in pixels, not mm2."""
    return {k: float(pred[k]-ref[k]) if pred[k] is not None and ref[k] is not None else None for k in FIELDS}


def summarize_errors(rows, seeds, bootstrap=2000):
    """Average signed and absolute errors over seeds, then weight exams equally.

    Rows contain one error for each case, model, reader, erosion and seed.
    Only complete cases contribute to a feature's paired aggregate; report coverage.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        groups[(r['model'], r['reference'], r['erosion'], r['feature'])].append(r)
    result = []
    for key, data in sorted(groups.items()):
        cases = defaultdict(list)
        for r in data:
            cases[(r['exam'], r['filename'])].append(r)
        per_exam = defaultdict(list)
        n_valid = 0
        expected = {0} if key[0] == 'A2_vs_A1' else set(seeds)
        for (exam, _), rs in cases.items():
            if len(rs) != len(expected) or {r['seed'] for r in rs} != expected:
                raise ValueError('Unmatched or duplicate seed rows')
            if any(r['error'] is None for r in rs):
                continue
            v = np.array([r['error'] for r in rs], float)
            if not np.isfinite(v).all():
                raise ValueError('Nonfinite error')
            per_exam[exam].append([v.mean(), np.abs(v).mean()])
            n_valid += 1
        x = np.array([np.mean(v, axis=0) for _, v in sorted(per_exam.items())])
        out = dict(zip(('model','reference','erosion','feature'), key), n_images=len(cases),
                   n_valid_images=n_valid, n_exams=len({e for e, _ in cases}), n_valid_exams=len(x),
                   bias=None, mae=None, mae_p025=None, mae_p975=None)
        if len(x):
            out.update(bias=float(x[:,0].mean()), mae=float(x[:,1].mean()))
        if len(x) >= 2:
            ids = np.random.default_rng(2026).integers(0,len(x),size=(bootstrap,len(x)))
            lo, hi = np.quantile(x[ids,1].mean(1), (.025,.975))
            out.update(mae_p025=float(lo), mae_p975=float(hi))
        result.append(out)
    return result
