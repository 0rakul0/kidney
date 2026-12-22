"""R4c: complementary single-plane shape prior, trained only on TRUSTED folds 1-3."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, zoom
from scipy.optimize import lsq_linear
from . import prepare_trusted as prep, trusted_blocks as blocks
from .r4a_single import loft

OUT = Path('results/family_r_04')
CLIP_MM = 18.
MAX_MODES = 6
RIDGE = .25
BLEND_MM = 6.
SHIFTS = (0, -6, 6)


def sdf(mask, spacing):
    m = np.asarray(mask, bool)
    if not m.any() or m.all():
        raise ValueError('Empty or full shape')
    d = distance_transform_edt(m, sampling=spacing) - distance_transform_edt(~m, sampling=spacing)
    return np.clip(d, -CLIP_MM, CLIP_MM).astype(np.float32)


def flips(mask):
    pts = np.argwhere(mask)
    if len(pts) < 16:
        raise ValueError('Insufficient observed foreground')
    centered = pts - pts.mean(0)
    return tuple(bool(np.sum(centered[:, i]**3) < 0) for i in range(2))


def orient(a, flags):
    return a[..., ::-1 if flags[0] else 1, ::-1 if flags[1] else 1]


def fit_shapes(masks, patients, spacing=prep.GRID_MM, max_modes=MAX_MODES):
    """Patient-balanced PCA of clipped SDFs on a half-resolution common grid.

    Fix in-plane signs by the central contour alone; average depth reflections
    because depth direction is not identifiable from one image.
    """
    if len(masks) != len(patients) or len(set(patients)) < 3:
        raise ValueError('At least three independent training patients required')
    fields = []
    for m in masks:
        if m.ndim != 3 or any(n % 2 != 1 for n in m.shape):
            raise ValueError('Expected odd centered volumes')
        f = orient(m, flips(m[m.shape[0]//2]))[::2, ::2, ::2]
        d = sdf(f, 2*spacing)
        fields.append((d + d[::-1]) * .5)
    x = np.stack(fields); del fields
    shape = x.shape[1:]
    w = np.array([1/patients.count(p) for p in patients], np.float32); w /= w.sum()
    flat = x.reshape(len(x), -1)
    mean = w @ flat
    flat -= mean
    flat *= np.sqrt(w)[:, None]
    eig, vec = np.linalg.eigh(flat @ flat.T)
    order = np.argsort(eig)[::-1]
    keep = order[eig[order] > max(float(eig.max())*1e-7, 1e-8)][:max_modes]
    # Each mode includes one standard deviation; coefficients have unit prior scale.
    modes = (vec[:, keep].T @ flat).reshape((-1, *shape))
    return mean.reshape(shape), modes, eig[keep]


def predict(mask, mean, modes, spacing=prep.GRID_MM):
    flags = flips(mask); observed = orient(np.asarray(mask, bool), flags)
    target = sdf(observed, spacing)
    coarse = target[::2, ::2]
    mid = mean.shape[0]//2
    if coarse.shape != mean.shape[1:] or mean.shape[0] % 2 != 1:
        raise ValueError('Incompatible observed and prior grid')
    coeff = np.zeros(len(modes), dtype=np.float32)
    if len(modes):
        a = modes[:, mid].reshape(len(modes), -1).T
        b = (coarse - mean[mid]).ravel()
        w = np.where(np.abs(coarse.ravel()) <= 9., 1., .1)
        w = np.sqrt(w / w.sum())
        design = np.vstack((a*w[:, None], np.sqrt(RIDGE)*np.eye(len(modes))))
        rhs = np.r_[b*w, np.zeros(len(modes))]
        fit = lsq_linear(design, rhs, bounds=(-2.5, 2.5))
        if not fit.success:
            raise ValueError('Shape coefficient fit failed')
        coeff = fit.x.astype(np.float32)
    f = mean + np.einsum('i,ijkl->jkl', coeff, modes) if len(modes) else mean.copy()
    fine = (2*f.shape[0]-1, *observed.shape)
    f = zoom(f, np.array(fine)/np.array(f.shape), order=1, prefilter=False)
    if f.shape != fine:
        raise ValueError('Unexpected interpolated shape')
    z = np.arange(f.shape[0])-f.shape[0]//2
    residual = target-f[f.shape[0]//2]
    f += np.exp(-.5*(z*spacing/BLEND_MM)**2).astype(np.float32)[:,None,None]*residual
    result = f >= 0
    result[result.shape[0]//2] = observed
    return orient(result, flags), coeff


def place(volume, shift):
    if shift == 0:
        return volume.copy(), 0
    out = np.zeros_like(volume)
    if shift > 0:
        out[shift:] = volume[:-shift]
        lost = int(volume[-shift:].sum())
    else:
        out[:shift] = volume[-shift:]
        lost = int(volume[:-shift].sum())
    return out, lost


def score(pred, truth, lost=0):
    hits = int((pred & truth).sum()); a = int(pred.sum())+lost; b = int(truth.sum())
    return dict(dice=2*hits/(a+b), iou=hits/(a+b-hits),
                volume_error_pct=100*(a-b)/b, clipped_pred_voxels=lost)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_canonical(row, record, cache, code_hash):
    # Never call this function for the reserved fold, even on cache hits.
    if row['split'] not in ('train', 'val'):
        raise ValueError('Reserved fold cannot enter shape library')
    import nibabel as nib
    a, b = nib.load(str(row['image'])), nib.load(str(row['mask']))
    if a.shape != b.shape or len(b.shape)!=3 or not np.allclose(a.affine,b.affine,rtol=0,atol=1e-3):
        raise ValueError('Image/mask geometry mismatch')
    if any(im.header.get_xyzt_units()[0] not in ('mm','unknown') for im in (a,b)):
        raise ValueError('Unsupported physical units')
    key = row['patient']+row['side']; path = cache/(key+'.npz')
    signature = json.dumps(dict(mask_sha256=digest(row['mask']), code=code_hash,
        grid=prep.GRID, spacing=prep.GRID_MM, split=row['split'], affine=b.affine.tolist(),
        reference={k:record[k] for k in ('volume_mm3','minor_mm','intermediate_mm','major_mm','depth_to_major','touches_border')}), sort_keys=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            if f['signature'].item() != signature:
                raise ValueError(f'Stale cache {path}; rename it before rebuilding')
            truth = f['truth']
            if truth.dtype!=np.bool_ or truth.shape!=prep.GRID or hashlib.sha256(truth.tobytes()).hexdigest()!=f['truth_sha256'].item():
                raise ValueError(f'Corrupted cache {path}')
    else:
        with blocks.open_native(row['mask'], b, cache) as proxy:
            geo,center,axes = blocks.geometry(proxy,b.affine)
            for name in ('volume_mm3','minor_mm','intermediate_mm','major_mm','depth_to_major'):
                if not np.isclose(geo[name],float(record[name]),rtol=1e-6,atol=1e-6):
                    raise ValueError(f'R4b geometry replay differs: {key} {name}')
            if geo['touches_border'] != (record['touches_border']=='True'):
                raise ValueError('R4b border audit mismatch')
            truth = blocks.canonical(proxy,b.affine,center,axes,prep.GRID,prep.GRID_MM)
        if any(np.take(truth,[0,-1],axis=i).any() for i in range(3)):
            raise ValueError(f'Canonical grid truncates {key}')
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, truth=truth, signature=signature, truth_sha256=hashlib.sha256(truth.tobytes()).hexdigest())
        tmp.replace(path)
    return truth


def summarize(rows):
    report = {}
    for shift in SHIFTS:
        group = [r for r in rows if r['shift_voxels']==shift]
        report[str(shift)] = {}
        for model in ('R4b_prior','SSM_mean','SSM_PCA'):
            rr=[r for r in group if r['model']==model]
            patients=sorted({r['patient'] for r in rr})
            pd=[np.mean([r['dice'] for r in rr if r['patient']==p]) for p in patients]
            if not rr:
                report[str(shift)][model]=dict(kidneys=0,patients=0,mean_dice=None,patient_balanced_dice=None,mean_iou=None,median_abs_volume_error_pct=None)
                continue
            report[str(shift)][model]=dict(kidneys=len(rr),patients=len(patients),mean_dice=float(np.mean([r['dice'] for r in rr])),
                patient_balanced_dice=float(np.mean(pd)),mean_iou=float(np.mean([r['iou'] for r in rr])),
                median_abs_volume_error_pct=float(np.median([abs(r['volume_error_pct']) for r in rr])))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=prep.DATA); args=p.parse_args()
    previous=prep.OUT; prior=json.loads((previous/'shape_prior.json').read_text(encoding='utf-8'))
    if prior.get('fit_split')!='train' or prior.get('test_pixels_read') is not False or prior.get('inventory_sha256')!=digest(previous/'inventory.csv'):
        raise ValueError('R4b prior/inventory provenance mismatch')
    manifest=args.root.parent/'download_manifest.json'
    if not manifest.exists() or prior.get('download_manifest_sha256')!=digest(manifest):
        raise ValueError('TRUSTED download manifest mismatch')
    inventory={(r['patient'],r['side']):r for r in read_csv(previous/'inventory.csv')}
    old={(r['patient'],r['side']):r for r in read_csv(previous/'validation.csv') if r['model']=='prior_p50'}
    pairs=prep.pair_files(args.root)
    OUT.mkdir(parents=True,exist_ok=True); cache=OUT/'canonical_cache'; cache.mkdir(exist_ok=True)
    code={p.name:digest(p) for p in (Path(__file__),Path(prep.__file__),Path(blocks.__file__),Path(loft.__code__.co_filename))}
    train=[]; patients=[]; val=[]
    for row in pairs:
        if row['split']=='test':
            continue
        key=(row['patient'],row['side']); record=inventory[key]
        if record['split']!=row['split'] or record['mask']!=row['mask'].name or record['image']!=row['image'].name:
            raise ValueError('R4b inventory mismatch')
        if row['split']=='train' and record['touches_border']=='True':
            print('Excluded clipped training mask',key,flush=True); continue
        print('Canonical',row['split'],''.join(key),flush=True)
        truth=load_canonical(row,record,cache,code)
        if row['split']=='train':
            train.append(truth); patients.append(row['patient'])
        else:
            val.append((row,truth))
    mean,modes,eig=fit_shapes(train,patients); del train
    np.savez_compressed(OUT/'shape_model.npz',mean=mean,modes=modes,eigenvalues=eig,spacing_mm=2*prep.GRID_MM)
    ratio=prior['depth_to_major_quantiles']['p50']; rows=[]; skipped=[]
    for row,truth in val:
        key=(row['patient'],row['side']); mid=truth.shape[0]//2
        for shift in SHIFTS:
            mask=truth[mid+shift]
            if mask.sum()<16 or mask.all():
                if shift==0:
                    raise ValueError(f'Invalid central validation slice: {key}')
                skipped.append(dict(patient=key[0],side=key[1],shift_voxels=shift,reason='insufficient_foreground'))
                continue
            baseline,_=loft(mask,ratio,(prep.GRID_MM,)*2,prep.GRID_MM,nz=truth.shape[0])
            avg,_=predict(mask,mean,modes[:0]); fitted,coef=predict(mask,mean,modes)
            for name,vol in (('R4b_prior',baseline),('SSM_mean',avg),('SSM_PCA',fitted)):
                assert np.array_equal(vol[mid],mask)
                aligned,lost=place(vol,shift); metrics=score(aligned,truth,lost)
                if shift==0 and name=='R4b_prior':
                    if key not in old or any(not np.isclose(metrics[m],float(old[key][m]),rtol=0,atol=1e-8) for m in ('dice','iou')):
                        raise ValueError(f'R4b baseline replay differs: {key}')
                rows.append(dict(patient=key[0],side=key[1],shift_voxels=shift,shift_mm=shift*prep.GRID_MM,
                                 model=name,**metrics))
        print('Validated',''.join(key),flush=True)
    if set(old)!={(r['patient'],r['side']) for r,_ in val}:
        raise ValueError('Validation membership mismatch')
    prep.write_csv(OUT/'validation.csv',rows)
    summary=dict(train_kidneys=len(patients),train_patients=len(set(patients)),val_kidneys=len(val),
        validation_patients=len({r['patient'] for r,_ in val}),modes=len(modes),test_pixels_read=False,
        central_baseline_replayed=True,pose='oracle PCA orientation; shifted plane evaluated in its known location',
        complementary_geometry_only=True,skipped_shifted_slices=skipped,results=summarize(rows))
    protocol=dict(code_sha256=code,prior_sha256=digest(previous/'shape_prior.json'),
        inventory_sha256=digest(previous/'inventory.csv'),baseline_sha256=digest(previous/'validation.csv'),
        clip_mm=CLIP_MM,ridge=RIDGE,blend_mm=BLEND_MM,max_modes=MAX_MODES,shifts_voxels=SHIFTS,
        training='patient-balanced PCA; in-plane sign from observed contour; depth reflection averaged',
        outputs={name:digest(OUT/name) for name in ('validation.csv','shape_model.npz')})
    for name,value in (('summary.json',summary),('protocol.json',protocol)):
        (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
