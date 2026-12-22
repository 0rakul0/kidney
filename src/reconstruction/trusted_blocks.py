"""Bounded-memory native-mask geometry and nearest-neighbor resampling for R4b."""
from contextlib import contextmanager
import gzip
from itertools import product
from pathlib import Path
import shutil
import tempfile

import numpy as np

BLOCK_VOXELS = 1_000_000


def tile_shape(shape, budget):
    if len(shape) != 3 or any(n <= 0 for n in shape) or budget < 1:
        raise ValueError('Invalid mask shape or block budget')
    steps = []
    for n in shape:
        step = min(int(n), max(1, int(budget)))
        steps.append(step)
        budget //= step
    return np.array(steps, dtype=np.int64)


def read_binary(proxy, start, steps):
    stop = np.minimum(np.asarray(proxy.shape), start + steps)
    a = np.asarray(proxy[tuple(slice(int(x), int(y)) for x, y in zip(start, stop))])
    if not ((a == 0) | (a == 1) | (a == 255)).all():
        raise ValueError('Unexpected consensus mask labels (expected 0, 1 or 255)')
    return a > 0


def foreground_blocks(proxy, steps):
    # NIfTI stores its first axis contiguously; advance the third axis last in storage.
    ranges = [range(0, n, int(s)) for n, s in zip(proxy.shape, steps)]
    for z, y, x in product(ranges[2], ranges[1], ranges[0]):
        start = np.array([x, y, z], dtype=np.int64)
        mask = read_binary(proxy, start, steps)
        if mask.any():
            yield np.argwhere(mask) + start


def geometry(proxy, affine, budget=BLOCK_VOXELS):
    """Two bounded passes: exact native voxel moments and projected extents."""
    affine = np.asarray(affine, float)
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-9:
        raise ValueError('Invalid mask geometry')
    steps = tile_shape(proxy.shape, budget)
    n = 0
    sums = np.zeros(3, np.float64)
    cross = np.zeros((3, 3), np.float64)
    border = False
    hi_index = np.asarray(proxy.shape) - 1
    for idx in foreground_blocks(proxy, steps):
        n += len(idx)
        border = border or bool(((idx == 0) | (idx == hi_index)).any())
        p = idx.astype(np.float64)
        sums += p.sum(0)
        cross += p.T @ p
    if n < 100:
        raise ValueError('Invalid foreground count')
    mean = sums / n
    cov = (cross - np.outer(sums, mean)) / (n - 1)
    A = affine[:3, :3]
    center = A @ mean + affine[:3, 3]
    eig, axes = np.linalg.eigh(A @ cov @ A.T)
    if eig.min() <= 0:
        raise ValueError('Degenerate 3D foreground')
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    projection = A.T @ axes
    for idx in foreground_blocks(proxy, steps):
        p = (idx - mean) @ projection
        lo = np.minimum(lo, p.min(0)); hi = np.maximum(hi, p.max(0))
    extent = hi - lo
    if (extent <= 0).any():
        raise ValueError('Degenerate projected extents')
    record = dict(volume_mm3=float(n * abs(np.linalg.det(A))),
                  minor_mm=float(extent[0]), intermediate_mm=float(extent[1]), major_mm=float(extent[2]),
                  depth_to_major=float(extent[0] / extent[2]), touches_border=border,
                  foreground_voxels=n, geometry_method='native_blockwise_exact_moments')
    return record, center, axes


def canonical(proxy, affine, center, axes, grid, grid_mm, budget=BLOCK_VOXELS):
    """Nearest sampling on the small common grid, reading each required native tile once."""
    inv = np.linalg.inv(affine)
    matrix = inv[:3, :3] @ axes * grid_mm
    offset = inv[:3, :3] @ (center - axes @ (np.array(grid) // 2 * grid_mm)) + inv[:3, 3]
    coords = matrix @ np.indices(grid, dtype=np.float64).reshape(3, -1) + offset[:, None]
    valid = ((coords >= 0) & (coords <= (np.asarray(proxy.shape) - 1)[:, None])).all(0)
    dest = np.flatnonzero(valid)
    idx = np.floor(coords[:, valid].T + .5).astype(np.int64)
    del coords, valid
    result = np.zeros(int(np.prod(grid)), dtype=bool)
    if not len(idx):
        return result.reshape(grid)
    steps = tile_shape(proxy.shape, budget)
    blocks = (np.asarray(proxy.shape) + steps - 1) // steps
    ids = np.ravel_multi_index((idx // steps).T, tuple(blocks), order='F')
    order = np.argsort(ids, kind='stable')
    boundaries = np.r_[0, np.flatnonzero(np.diff(ids[order])) + 1, len(order)]
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        take = order[left:right]
        start = np.asarray(np.unravel_index(ids[take[0]], tuple(blocks), order='F')) * steps
        tile = read_binary(proxy, start, steps)
        local = idx[take] - start
        result[dest[take]] = tile[tuple(local.T)]
    return result.reshape(grid)


@contextmanager
def open_native(path, header_image, work):
    """Spool gzip once to a temporary .nii on the output disk; never cache patient data in RAM."""
    import nibabel as nib
    path = Path(path)
    if not path.name.lower().endswith('.nii.gz'):
        yield header_image.dataobj
        return
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    expected = int(np.prod(header_image.shape, dtype=np.int64)) * header_image.get_data_dtype().itemsize
    expected += int(getattr(header_image.dataobj, 'offset', 0))
    if shutil.disk_usage(work).free < expected + 64 * 1024**2:
        raise OSError(f'Insufficient temporary disk space for {path.name}: need about {expected / 2**30:.2f} GiB plus margin')
    with tempfile.TemporaryDirectory(prefix='trusted_native_', dir=work) as tmp:
        uncompressed = Path(tmp) / 'mask.nii'
        with gzip.open(path, 'rb') as src, uncompressed.open('wb') as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024**2)
        native = nib.load(str(uncompressed), mmap=False, keep_file_open=False)
        if native.shape != header_image.shape or not np.allclose(native.affine, header_image.affine, rtol=0, atol=1e-6):
            raise ValueError('Temporary NIfTI geometry mismatch')
        yield native.dataobj
