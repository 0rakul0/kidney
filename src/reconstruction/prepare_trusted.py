"""R4b: audit TRUSTED geometry, fit train-only shape prior, validate on single cuts."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform
from .r4a_single import loft

DATA=Path('dataset_aumentado/trusted/data')
OUT=Path('results/family_r_03')
# Official ultrasound CV patient groups from IRCAD/trusted_code_nsd configs/anaconfig.yml.
FOLDS=(('263','794','592','206','579','915','250'),
       ('561','418','636','258','283','610','517'),
       ('443','506','641','398','711','532','371','721','735','680'),
       ('755','510','701','948','329','704','399'),
       ('861','200','220','716','348','466','738','314'))
GRID=(129,129,129)
GRID_MM=1.5


def patient_fold(patient):
    found=[i+1 for i,g in enumerate(FOLDS) if patient in g]
    if len(found)!=1:
        raise ValueError(f'Patient not in official US folds: {patient}')
    return found[0]


def pair_files(root):
    def index(folder,kind):
        rows={}
        for p in sorted(folder.iterdir()):
            if not p.is_file() or not p.name.lower().endswith(('.nii','.nii.gz')):
                continue
            m=re.fullmatch(r'(?:KDY_)?(\d+)([LR])_'+kind+r'US\.nii(?:\.gz)?',p.name,re.I)
            if not m:
                raise ValueError('Unexpected TRUSTED filename: '+p.name)
            patient,side=m[1],m[2].upper(); key=(patient,side)
            if key in rows:
                raise ValueError('Duplicate kidney '+str(key))
            rows[key]=p
        return rows
    images=index(root/'US_images','img')
    masks=index(root/'US_masks'/'GT_estimated_masksUS','mask')
    if set(images)!=set(masks) or not images:
        raise ValueError('Missing image/consensus mask pairs')
    rows=[]
    for key in sorted(images):
        fold=patient_fold(key[0]); split='train' if fold<=3 else 'val' if fold==4 else 'test'
        rows.append(dict(patient=key[0],side=key[1],fold=fold,split=split,image=images[key],mask=masks[key]))
    if len(rows)!=59 or len({r['patient'] for r in rows})!=39:
        raise ValueError('Expected 59 US volumes from 39 patients; inspect release before proceeding')
    return rows


def mask_geometry(mask, affine):
    mask=np.asarray(mask,bool); affine=np.asarray(affine,float)
    if mask.ndim!=3 or affine.shape!=(4,4) or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3,:3]))<1e-9:
        raise ValueError('Invalid mask geometry')
    n=int(mask.sum())
    if n<100 or n>8_000_000:
        raise ValueError('Invalid foreground count')
    idx=np.argwhere(mask)
    sample=idx[::max(1,int(np.ceil(n/100000)))]
    world=sample @ affine[:3,:3].T + affine[:3,3]
    center=world.mean(0)
    eig,axes=np.linalg.eigh(np.cov((world-center).T))
    if eig.min()<=0:
        raise ValueError('Degenerate 3D foreground')
    # Columns minor, intermediate, major. Sign is arbitrary; no laterality inferred.
    extent=np.ptp((world-center)@axes,axis=0)
    border=any(np.take(mask,[0,-1],axis=ax).any() for ax in range(3))
    ratio=float(extent[0]/extent[2])
    return dict(volume_mm3=float(n*abs(np.linalg.det(affine[:3,:3]))),
                minor_mm=float(extent[0]),intermediate_mm=float(extent[1]),major_mm=float(extent[2]),
                depth_to_major=ratio,touches_border=bool(border)),center,axes


def canonical(mask,affine,center,axes):
    # output depth, intermediate, long axis; center/pose from 3D truth only for controlled validation.
    inv=np.linalg.inv(affine); matrix=inv[:3,:3]@axes*GRID_MM
    offset=inv[:3,:3]@(center-axes@(np.array(GRID)//2*GRID_MM))+inv[:3,3]
    return affine_transform(mask.astype(np.uint8),matrix,offset=offset,output_shape=GRID,order=0,prefilter=False)>0


def overlap(a,b):
    total=int(a.sum()+b.sum()); hits=int((a&b).sum()); union=int((a|b).sum())
    return dict(dice=2*hits/total if total else None,iou=hits/union if union else None)


def inspect(row):
    import nibabel as nib
    a,b=nib.load(str(row['image'])),nib.load(str(row['mask']))
    if len(a.shape)!=3 or a.shape!=b.shape or not np.allclose(a.affine,b.affine,rtol=0,atol=1e-3):
        raise ValueError('Image/mask geometry mismatch: '+str(row['mask']))
    units=[im.header.get_xyzt_units()[0] for im in (a,b)]
    if any(u not in ('mm','unknown') for u in units):
        raise ValueError('Unexpected NIfTI units')
    # Dataset documentation specifies millimetres; record if header unit is absent.
    record=dict(patient=row['patient'],side=row['side'],fold=row['fold'],split=row['split'],
                image=row['image'].name,mask=row['mask'].name,shape='x'.join(map(str,b.shape)),
                spacing_mm=';'.join(map(str,np.linalg.norm(b.affine[:3,:3],axis=0))),units_assumed_mm='unknown' in units)
    if row['split']=='test':
        return record,None,None,None,None # header only; no held-out voxels
    if np.prod(b.shape,dtype=np.int64)>300_000_000:
        raise ValueError('Mask exceeds memory safety limit')
    arr=np.asanyarray(b.dataobj)
    if not np.isin(arr,[0,1,255]).all():
        raise ValueError('Unexpected consensus mask labels: '+str(row['mask']))
    mask=arr>0
    geo,center,axes=mask_geometry(mask,b.affine); record.update(geo)
    return record,mask,b.affine,center,axes


def fit_prior(rows):
    by_patient={}
    for r in rows:
        if r['split']=='train' and not r['touches_border']:
            by_patient.setdefault(r['patient'],[]).append(r['depth_to_major'])
    if len(by_patient)<5:
        raise ValueError('Too few unclipped training patients; inspect inventory')
    ratios=np.array([np.median(v) for _,v in sorted(by_patient.items())])
    if not np.isfinite(ratios).all() or (ratios<.05).any() or (ratios>1.5).any():
        raise ValueError('Invalid training ratios')
    return dict(fit_split='train',folds=[1,2,3],test_pixels_read=False,n_train_patients=len(ratios),
        depth_to_major_quantiles=dict(zip(('p10','p50','p90'),map(float,np.quantile(ratios,[.1,.5,.9])))),
        model='parametric loft; patient-balanced minor/major prior; excludes border-touching masks')


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=DATA); args=p.parse_args()
    rows=pair_files(args.root); OUT.mkdir(parents=True,exist_ok=True)
    inventory=[]
    for r in rows:
        info,*_=inspect(r); inventory.append(info)
        print(r['split'],r['patient']+r['side'],flush=True)
    write_csv(OUT/'inventory.csv',inventory)
    prior=fit_prior(inventory)
    manifest=args.root.parent/'download_manifest.json'
    prior['download_manifest_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None
    prior['inventory_sha256']=hashlib.sha256((OUT/'inventory.csv').read_bytes()).hexdigest()
    (OUT/'shape_prior.json').write_text(json.dumps(prior,indent=2,allow_nan=False),encoding='utf-8')
    metrics=[]
    for row in rows:
        if row['split']!='val':
            continue
        info,mask,aff,center,axes=inspect(row)
        truth=canonical(mask,aff,center,axes)
        if any(np.take(truth,[0,-1],axis=i).any() for i in range(3)):
            raise ValueError('Canonical validation grid truncates a kidney')
        mid=GRID[0]//2; observed=truth[mid]
        for name,ratio in [('fixed_demo',.45),('prior_p50',prior['depth_to_major_quantiles']['p50'])]:
            pred,_=loft(observed,ratio,(GRID_MM,GRID_MM),GRID_MM,nz=GRID[0])
            # Full-volume overlap, not conditional on observed or interpolated region.
            metrics.append(dict(patient=row['patient'],side=row['side'],model=name,**overlap(pred,truth),
                estimated_volume_mm3=float(pred.sum()*GRID_MM**3),reference_grid_volume_mm3=float(truth.sum()*GRID_MM**3),
                reference_native_volume_mm3=info['volume_mm3'],ratio=ratio))
    write_csv(OUT/'validation.csv',metrics)
    report=dict(train_patients=len({r['patient'] for r in rows if r['split']=='train'}),
        val_patients=len({r['patient'] for r in rows if r['split']=='val'}),test_patients=len({r['patient'] for r in rows if r['split']=='test'}),
        prior=prior,validation='oracle central PCA plane of a 3D reference, one slice only supplied to estimator',
        test_pixels_read=False,results={})
    for model in ('fixed_demo','prior_p50'):
        chosen=[r for r in metrics if r['model']==model]
        by_patient={p:[r['dice'] for r in chosen if r['patient']==p] for p in sorted({r['patient'] for r in chosen})}
        report['results'][model]=dict(kidneys=len(chosen),mean_dice=float(np.mean([r['dice'] for r in chosen])),
            patient_balanced_dice=float(np.mean([np.mean(v) for v in by_patient.values()])),mean_iou=float(np.mean([r['iou'] for r in chosen])))
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
