"""H1a: compare cortical descriptors from archived predictions and independent readers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from . import cortical_features as h

SOURCE = Path('results/native_capsule_04')
BASE = Path('results/family_g_03')
OUT = Path('results/family_h_01')
SEEDS = (42, 123, 2026)


def digest(path):
    with path.open('rb') as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def bytes_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def index(rows):
    result={r['filename']:r for r in rows}
    if len(result)!=len(rows):
        raise ValueError('Duplicate filenames in manifest')
    return result


def validation_manifest(root):
    meta=load(SOURCE/'protocol.json')
    for path in (SOURCE/'folds.csv',root/'manifest.csv'):
        if digest(path)!=meta['sha256'][path.name]:
            raise ValueError('Changed source manifest: '+str(path))
    all_rows=index(read(root/'manifest.csv')); folds=index(read(SOURCE/'folds.csv'))
    expected={n:r['split'] for n,r in all_rows.items() if r['split'] in ('train','val')}
    if {n:r['split'] for n,r in folds.items()}!=expected or len(folds)!=284:
        raise ValueError('Unexpected development partition')
    for key in ('exam_id','image_sha1'):
        seen={}
        for r in all_rows.values():
            if seen.setdefault(r[key],r['split'])!=r['split']:
                raise ValueError('Split overlap: '+key)
    if any(folds[n]['exam_id']!=all_rows[n]['exam_id'] for n in folds):
        raise ValueError('Exam metadata mismatch')
    val=[r for n,r in sorted(folds.items()) if r['split']=='val']
    if len(val)!=50 or len({r['exam_id'] for r in val})!=40:
        raise ValueError('Unexpected validation cohort')
    return val


def baseline(seed,names):
    folder=BASE/f'G3b_F8_k3_deform_a0.5_s{seed}'
    p=load(folder/'protocol.json'); s=load(folder/'summary.json')
    expected=dict(variant='G3b',arm=8,seed=seed,k=3,deformable=True,atlas_alpha=.5,test_access=False)
    if any(p.get(k)!=v for k,v in expected.items()):
        raise ValueError('Baseline protocol mismatch')
    annotations=folder/'annotations.csv'; metric=folder/f"val_{s['epoch']}.csv"
    if (p['sha256']['folds.csv']!=digest(SOURCE/'folds.csv') or p['sha256']['annotations.csv']!=digest(annotations)
            or s['sha256']!=digest(folder/'best.pth')):
        raise ValueError('Baseline provenance mismatch')
    a=index(read(annotations)); scores=index(read(metric))
    if set(scores)!=names or len(a)!=284 or {p.name for p in (folder/'masks').glob('*.png')}!=names:
        raise ValueError('Unexpected baseline archive cohort')
    return folder,a,scores,dict(seed=seed,protocol_sha256=digest(folder/'protocol.json'),
                               weights_sha256=s['sha256'],annotations_sha256=digest(annotations),metrics_sha256=digest(metric))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true',help='Optional local R5a parametric preview of first validation case')
    args=cli.parse_args()
    from . import train_oof_resolutions as o
    o.audit()  # checks metadata and filenames only; no test pixels
    rows=validation_manifest(o.ROOT); names={r['filename'] for r in rows}
    archives={s:baseline(s,names) for s in SEEDS}
    features,errors,provenance=[],[],[]; paired_count=0; preview=None
    for row in rows:
        name,exam=row['filename'],row['exam_id']
        image=o.pipe.read_gray(o.FULL/'images'/name)
        if image.dtype!=np.uint8 or bytes_hash(image)!=row['full_sha256']:
            raise ValueError('Changed original grayscale image: '+name)
        cap=o.pipe.read_gray(SOURCE/'val'/name)>0
        a,ca,_=o.labels(name,1); b,cb,_=o.labels(name,2)
        if any(x.shape!=image.shape for x in (cap,a,b,ca,cb)) or not all((a==c).any() for c in (1,2,3)):
            raise ValueError('Invalid source labels: '+name)
        paired=all((b==c).any() for c in (1,2,3)); paired_count+=int(paired)
        maps={('A1',0):a}
        if paired: maps['A2',0]=b
        record=dict(filename=name,exam=exam,image_sha256=bytes_hash(image),a1_sha256=bytes_hash(a),
                    a2_sha256=bytes_hash(b),predicted_capsule_sha256=bytes_hash(cap),paired=int(paired))
        for seed,(folder,annotations,scores,_) in archives.items():
            annotation=annotations[name]
            if (annotation['split']!='val' or annotation['exam']!=exam or int(annotation['paired'])!=int(paired)
                    or annotation['sha256_a']!=record['a1_sha256'] or annotation['sha256_b']!=record['a2_sha256']):
                raise ValueError('Changed reader labels: '+name)
            pred=o.pipe.read_gray(folder/'masks'/name)
            if pred.shape!=image.shape or not np.isin(pred,[0,1,2,3]).all() or np.any((pred>0)&~cap):
                raise ValueError('Invalid archived prediction: '+name)
            score=o.pipe.metrics(pred,a)
            if any(not np.isclose(float(score[k]),float(scores[name][k]),rtol=0,atol=1e-8)
                   for k in ('cortex_iou','mean_foreground_iou','cortex_dice')):
                raise ValueError('Archived mask metrics differ: '+name)
            maps['G3b',seed]=pred; record[f'prediction_s{seed}_sha256']=bytes_hash(pred)
        provenance.append(record)
        for erosion in (0,1):
            measured={key:h.describe(image,mask==1,erosion) for key,mask in maps.items()}
            for (model,seed),value in measured.items():
                features.append(dict(filename=name,exam=exam,model=model,seed=seed,erosion=erosion,**value))
            pairs=[('G3b',s,'A1_50',measured['G3b',s],measured['A1',0]) for s in SEEDS]
            if paired:
                pairs += [('G3b',s,'A2_49',measured['G3b',s],measured['A2',0]) for s in SEEDS]
                pairs += [('A2_vs_A1',0,'paired_49',measured['A2',0],measured['A1',0])]
            for model,seed,reference,pred,ref in pairs:
                for key,error in h.pair_error(pred,ref).items():
                    errors.append(dict(filename=name,exam=exam,model=model,seed=seed,reference=reference,
                                       erosion=erosion,feature=key,error=error))
        if args.preview and preview is None:
            preview=(image,cap,maps['G3b',42],name)
    if paired_count!=49:
        raise ValueError('Expected 49 complete reader pairs')
    summary=h.summarize_errors(errors,SEEDS)
    OUT.mkdir(parents=True,exist_ok=True)
    for filename,values in [('features.csv',features),('errors.csv',errors),('summary.csv',summary),('sources.csv',provenance)]:
        write(OUT/filename,values)
    protocol=dict(test_access=False,exploratory=True,prior_test_exposure=True,models=['G3b','A1','A2'],
        seeds=list(SEEDS),validation_images=50,validation_exams=40,reader_pairs=49,
        image='original 8-bit grayscale, no CLAHE, resize or ROI intensity normalization',
        erosions_pixels=[0,1],min_pixels=h.MIN_PIXELS,min_pairs=h.MIN_PAIRS,gray_levels=h.LEVELS,
        glcm='symmetric pooled four unit-offset directions; both pixels inside ROI; energy=sum(p^2)',
        bootstrap=2000,aggregation='seed mean of signed/absolute errors, then exam-balanced mean',
        source_sha256=digest(SOURCE/'folds.csv'),archives=[archives[s][3] for s in SEEDS],
        code_sha256={p.name:digest(p) for p in (Path(__file__),Path(h.__file__))},
        outputs={n:digest(OUT/n) for n in ('features.csv','errors.csv','summary.csv','sources.csv')})
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False),encoding='utf-8')
    for r in summary:
        if r['feature']=='mean_gray': print(r,flush=True)
    if preview is not None:
        from src.reconstruction import r4a_single as r4
        im,cap,pred,name=preview
        prior=load(Path('results/family_r_03/shape_prior.json'))
        if prior.get('fit_split')!='train' or prior.get('test_pixels_read') is not False:
            raise ValueError('Unexpected shape prior provenance')
        # Tight crop without resizing; pixel units because physical calibration is unavailable.
        yy,xx=np.where(cap)
        if len(yy)<16:
            raise ValueError('First validation capsule is too small for optional preview')
        step=max(1,int(np.ceil(max(np.ptp(yy)+1,np.ptp(xx)+1)/192)))
        sl=np.s_[yy.min():yy.max()+1:step,xx.min():xx.max()+1:step]
        spacing=(float(step),float(step))
        envelope,info=r4.loft(cap[sl],prior['depth_to_major_quantiles']['p50'],spacing,float(step))
        anatomy,intensity=r4.observed_intensity(envelope,cap[sl],im[sl],pred[sl])
        r4.write_viewer(envelope,anatomy,intensity,spacing,float(step),OUT/'r5a_preview.html','unidades de pixel')
        (OUT/'r5a_preview.json').write_text(json.dumps(dict(filename=name,model='G3b',seed=42,estimated_envelope=True,
            observed_plane_only=True,units='pixels',display_sampling_step=step,method='R4b parametric; not R4c SSM; unknown acquisition pose',**info),indent=2),encoding='utf-8')
    print('H1a:',OUT,flush=True)


if __name__=='__main__':
    main()
