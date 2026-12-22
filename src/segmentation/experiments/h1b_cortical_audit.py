"""H1b: matched cortical measurement audit of frozen G3b/G6g predictions."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = ('G3b', 'G6g_none', 'G6g_mean', 'G6g_individual')
SEEDS = (42, 123, 2026)
PAIRS = tuple((m, 'G3b') for m in MODELS[1:]) + (
    ('G6g_individual', 'G6g_none'), ('G6g_individual', 'G6g_mean'))
G6G = Path('results/family_g_10')
H1A = Path('results/family_h_01')
OUT = Path('results/family_h_02')
BOOTSTRAP = 10000
MIN_PIXELS = 32


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify_seal(folder):
    marker = folder/'complete.json'
    manifest = load(marker)['sha256']
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*')
              if p.is_file() and p != marker}
    if set(manifest) != actual:
        raise ValueError('Missing or additional files in sealed archive: '+str(folder))
    for name, sha in manifest.items():
        if digest(folder/name) != sha:
            raise ValueError('Changed sealed file: '+str(folder/name))
    return digest(marker)


def spatial(image, pred, ref, capsule, reader_capsule):
    """Reference-relative omissions/additions; no pathological brightness threshold."""
    image, pred, ref, capsule, reader_capsule = map(np.asarray, (image,pred,ref,capsule,reader_capsule))
    if (image.ndim != 2 or image.dtype != np.uint8 or any(x.shape != image.shape for x in (pred,ref,capsule,reader_capsule))
            or not np.isin(pred,[0,1,2,3]).all() or not np.isin(ref,[0,1,2,3]).all()
            or capsule.dtype != np.bool_ or reader_capsule.dtype != np.bool_
            or np.any((pred>0)&~capsule) or np.any((ref>0)&~reader_capsule)):
        raise ValueError('Invalid aligned original image, labels or capsule')
    r, p = ref==1, pred==1
    hit, miss, add = r&p, r&~p, p&~r
    n = int(r.sum())
    cut = float(np.percentile(image[r],90)) if n>=MIN_PIXELS else None
    bright = r & (image>=cut) if cut is not None else np.zeros(r.shape,bool)
    other = r & ~bright if cut is not None else bright.copy()
    def ratio(x,y):
        k=int(y.sum()); return float((x&y).sum()/k) if k else None
    def moment(mask,stat):
        return float(stat(image[mask])) if mask.sum()>=MIN_PIXELS else None
    mh, mm = moment(hit,np.mean), moment(miss,np.mean)
    sh, sm = moment(hit,np.std), moment(miss,np.std)
    return dict(reference_px=n, predicted_px=int(p.sum()), retained_px=int(hit.sum()), missed_px=int(miss.sum()),
        missed_outside_capsule_px=int((miss&~capsule).sum()), missed_inside_capsule_px=int((miss&capsule).sum()),
        missed_as_unknown_inside_px=int((miss&capsule&(pred==0)).sum()),
        missed_as_medulla_px=int((miss&(pred==2)).sum()), missed_as_cec_px=int((miss&(pred==3)).sum()),
        added_px=int(add.sum()), added_unknown_inside_reader_px=int((add&reader_capsule&(ref==0)).sum()),
        added_other_tissue_px=int((add&np.isin(ref,[2,3])).sum()), added_outside_reader_px=int((add&~reader_capsule).sum()),
        reference_p90=cut, bright_px=int(bright.sum()), other_px=int(other.sum()),
        recall_all=ratio(p,r), recall_bright=ratio(p,bright), recall_other=ratio(p,other),
        omitted_outside_fraction=ratio(~capsule,r), omitted_inside_fraction=ratio(miss&capsule,r),
        retained_mean_gray=mh, omitted_mean_gray=mm, retained_std_gray=sh, omitted_std_gray=sm,
        omitted_minus_retained_gray=mm-mh if mm is not None and mh is not None else None,
        omitted_minus_retained_std=sm-sh if sm is not None and sh is not None else None)


def aggregate(values, exams, bootstrap=BOOTSTRAP):
    """Equal exam weighting after averaging images; paired bootstrap on exam means."""
    groups=defaultdict(list)
    for exam,value in zip(exams,values):
        groups[exam].append(value)
    v=np.asarray([np.mean(x) for _,x in sorted(groups.items())],float)
    if not len(v): return None,None,None
    if not np.isfinite(v).all(): raise ValueError('Nonfinite paired statistic')
    if len(v)==1: return float(v.mean()),None,None
    ids=np.random.default_rng(2026).integers(0,len(v),size=(bootstrap,len(v)))
    lo,hi=np.quantile(v[ids].mean(1),(.025,.975))
    return float(v.mean()),float(lo),float(hi)


def matched_errors(rows, models=MODELS, seeds=SEEDS, bootstrap=BOOTSTRAP):
    """Both readers on identical complete cases, all seeds and all models.

    Mean absolute error is computed BEFORE averaging readers or seeds.
    Human disagreement is evaluated on exactly the same available cases.
    """
    groups=defaultdict(dict)
    for r in rows:
        group=groups[(r['erosion'],r['feature'])]
        key=(r['model'],r['seed'],r['reference'],r['exam'],r['filename'])
        if key in group: raise ValueError('Duplicate measurement')
        group[key]=r['error']
    summary, contrasts=[],[]
    for (erosion,feature), data in sorted(groups.items()):
        cases=sorted({(e,f) for m,s,r,e,f in data if m==models[0] and s==seeds[0] and r=='A2_49'})
        expected={(m,s,r,e,f) for m in models for s in seeds for r in ('A1_50','A2_49') for e,f in cases}
        expected|={('A2_vs_A1',0,'paired_49',e,f) for e,f in cases}
        if not expected<=set(data): raise ValueError('Missing matched measurement')
        if any((e,f) not in cases for m,s,r,e,f in data if r in ('A2_49','paired_49')):
            raise ValueError('Unmatched reader pair')
        valid=[]; errors={m:[] for m in models}; human=[]
        for e,f in cases:
            h=data['A2_vs_A1',0,'paired_49',e,f]
            x={m:[data[m,s,r,e,f] for s in seeds for r in ('A1_50','A2_49')] for m in models}
            if h is None or any(v is None for a in x.values() for v in a): continue
            if not np.isfinite([h]+[v for a in x.values() for v in a]).all(): raise ValueError('Nonfinite measurement')
            valid.append(e); human.append(abs(h))
            for m,a in x.items(): errors[m].append([np.mean(a),np.mean(np.abs(a))])
        common=dict(erosion=erosion,feature=feature,n_images=len(cases),n_exams=len({e for e,_ in cases}),
                    n_valid_images=len(valid),n_valid_exams=len(set(valid)))
        hm,hlo,hhi=aggregate(human,valid,bootstrap)
        summary.append(dict(model='A2_vs_A1',**common,bias=None,mae=hm,mae_p025=hlo,mae_p975=hhi))
        for m in models:
            a=np.asarray(errors[m]).reshape(-1,2)
            bias=aggregate(a[:,0],valid,bootstrap)[0]
            mae,lo,hi=aggregate(a[:,1],valid,bootstrap)
            summary.append(dict(model=m,**common,bias=bias,mae=mae,mae_p025=lo,mae_p975=hi))
        pairs=[(m,c) for m,c in PAIRS if m in models and c in models]+[(m,'A2_vs_A1') for m in models]
        for m,c in pairs:
            x=np.asarray(errors[m]).reshape(-1,2)[:,1]
            y=np.asarray(human) if c=='A2_vs_A1' else np.asarray(errors[c]).reshape(-1,2)[:,1]
            d,lo,hi=aggregate(x-y,valid,bootstrap)
            contrasts.append(dict(model=m,control=c,**common,delta_mae=d,p025=lo,p975=hi))
    return summary,contrasts


def spatial_report(rows, bootstrap=BOOTSTRAP):
    fields=('recall_all','recall_bright','recall_other','omitted_outside_fraction','omitted_inside_fraction',
            'omitted_minus_retained_gray','omitted_minus_retained_std')
    summary, contrasts=[],[]
    for reader in ('A1','A2'):
        idx={(r['model'],r['seed'],r['exam'],r['filename']):r for r in rows if r['reader']==reader}
        if len(idx)!=sum(r['reader']==reader for r in rows): raise ValueError('Duplicate spatial row')
        cases=sorted({(e,f) for m,s,e,f in idx if m==MODELS[0] and s==SEEDS[0]})
        if set(idx)!={(m,s,e,f) for m in MODELS for s in SEEDS for e,f in cases}:
            raise ValueError('Unmatched spatial cohort')
        for field in fields:
            v={m:[] for m in MODELS}; exams=[]
            for e,f in cases:
                x={m:[idx[m,s,e,f][field] for s in SEEDS] for m in MODELS}
                if any(t is None for a in x.values() for t in a): continue
                exams.append(e)
                for m,a in x.items(): v[m].append(np.mean(a))
            common=dict(reader=reader,metric=field,n_images=len(cases),n_exams=len({e for e,_ in cases}),
                        n_valid_images=len(exams),n_valid_exams=len(set(exams)))
            for m in MODELS:
                mean,lo,hi=aggregate(v[m],exams,bootstrap)
                summary.append(dict(model=m,**common,mean=mean,p025=lo,p975=hi))
            for m,c in PAIRS:
                d,lo,hi=aggregate(np.asarray(v[m])-np.asarray(v[c]),exams,bootstrap)
                contrasts.append(dict(model=m,control=c,**common,delta=d,p025=lo,p975=hi))
    return summary,contrasts


def run(output):
    from . import h1_cortical_audit as a
    from . import train_oof_resolutions as o, human_consensus as human
    h=a.h
    if output.exists() or output.with_name(output.name+'.building').exists():
        raise FileExistsError('Preserve existing H1b output; choose a new --output')
    o.audit()
    rows=a.validation_manifest(o.ROOT); names={r['filename'] for r in rows}
    old=load(H1A/'protocol.json')
    if old['test_access'] is not False or old['seeds']!=list(SEEDS) or old['source_sha256']!=digest(a.SOURCE/'folds.csv'):
        raise ValueError('Unexpected H1a protocol')
    for n,sha in old['outputs'].items():
        if digest(H1A/n)!=sha: raise ValueError('Changed H1a output '+n)
    if old['code_sha256']!={p.name:digest(p) for p in (Path(a.__file__),Path(h.__file__))}:
        raise ValueError('H1a feature implementation changed')
    sources=a.index(a.read(H1A/'sources.csv'))
    if set(sources)!=names: raise ValueError('Changed H1a cohort')
    archives={s:a.baseline(s,names) for s in SEEDS}
    if old['archives']!=[archives[s][3] for s in SEEDS]: raise ValueError('Changed G3b archive')
    context_sha=verify_seal(G6G/'context')
    runs={}; provenance=[]
    for m in MODELS[1:]:
        for s in SEEDS:
            folder=G6G/f'{m}_s{s}'; p=load(folder/'protocol.json'); selected=load(folder/'summary.json')
            expected=dict(variant=m,seed=s,test_access=False,context_sha256=context_sha,
                          baseline_sha256=archives[s][3]['weights_sha256'])
            if any(p.get(k)!=v for k,v in expected.items()): raise ValueError('G6g protocol mismatch '+str(folder))
            seal=verify_seal(folder); export=folder/'exports'; meta=load(export/'protocol.json')
            if meta!=dict(epoch=selected['epoch'],adapter_sha256=selected['sha256'],protocol_sha256=digest(folder/'protocol.json')):
                raise ValueError('G6g selected epoch mismatch '+str(folder))
            if digest(folder/'best_adapter.pth')!=selected['sha256']: raise ValueError('Changed adapter')
            metrics=a.read(export/'metrics.csv'); idx={(r['reference'],r['filename']):r for r in metrics}
            if (len(metrics)!=148 or len(idx)!=148 or any(r['model']!=m or int(r['seed'])!=s for r in metrics)
                    or {x.name for x in (export/'masks').glob('*.png')}!=names):
                raise ValueError('Unexpected G6g validation export')
            runs[m,s]=(export/'masks',idx)
            provenance.append(dict(model=m,seed=s,run_seal_sha256=seal,selected_epoch=selected['epoch'],adapter_sha256=selected['sha256']))
    features,errors,spatial_rows,source_rows=[],[],[],[]
    for i,row in enumerate(rows,1):
        name,exam=row['filename'],row['exam_id']
        image=o.pipe.read_gray(o.FULL/'images'/name); cap=o.pipe.read_gray(a.SOURCE/'val'/name)>0
        y,ca,_=o.labels(name,1); b,cb,_=o.labels(name,2)
        paired=all((b==c).any() for c in (1,2,3)); src=sources[name]
        expected=dict(exam=exam,image_sha256=a.bytes_hash(image),a1_sha256=a.bytes_hash(y),a2_sha256=a.bytes_hash(b),
                      predicted_capsule_sha256=a.bytes_hash(cap),paired=str(int(paired)))
        if any(src[k]!=v for k,v in expected.items()) or row['full_sha256']!=expected['image_sha256'] or image.dtype!=np.uint8:
            raise ValueError('Changed H1a source '+name)
        maps={('A1',0):y}; refs=[('A1_50','A1',y,ca)]
        if paired: maps['A2',0]=b; refs.append(('A2_49','A2',b,cb))
        for s in SEEDS:
            pred=o.pipe.read_gray(archives[s][0]/'masks'/name)
            if a.bytes_hash(pred)!=src[f'prediction_s{s}_sha256']: raise ValueError('Changed baseline mask '+name)
            maps['G3b',s]=pred
            for m in MODELS[1:]:
                folder,idx=runs[m,s]; pred=o.pipe.read_gray(folder/name)
                if pred.shape!=image.shape or not np.isin(pred,[0,1,2,3]).all() or np.any((pred>0)&~cap):
                    raise ValueError('Invalid G6g prediction '+name)
                scores=[('A1_50',o.pipe.metrics(pred,y))]
                if paired: scores += [('A2_49',o.pipe.metrics(pred,b)),('soft_49',human.score_pair(pred,y,b))]
                for ref,score in scores:
                    saved=idx[ref,name]
                    if saved['exam']!=exam or any(not np.isclose(float(score[k]),float(saved[k]),rtol=0,atol=1e-8)
                            for k in ('cortex_iou','mean_foreground_iou','cortex_dice')):
                        raise ValueError('G6g metric replay mismatch '+name)
                maps[m,s]=pred
        for (m,s),pred in maps.items():
            if m not in MODELS: continue
            source_rows.append(dict(filename=name,exam=exam,model=m,seed=s,mask_sha256=a.bytes_hash(pred)))
            for _,reader,ref,rcap in refs:
                spatial_rows.append(dict(filename=name,exam=exam,model=m,seed=s,reader=reader,**spatial(image,pred,ref,cap,rcap)))
        for erosion in (0,1):
            measured={k:h.describe(image,v==1,erosion) for k,v in maps.items()}
            for (m,s),v in measured.items(): features.append(dict(filename=name,exam=exam,model=m,seed=s,erosion=erosion,**v))
            pairs=[(m,s,ref,measured[m,s],measured[reader,0]) for m in MODELS for s in SEEDS for ref,reader,_,_ in refs]
            if paired: pairs.append(('A2_vs_A1',0,'paired_49',measured['A2',0],measured['A1',0]))
            for m,s,ref,p,r in pairs:
                for field,error in h.pair_error(p,r).items():
                    errors.append(dict(filename=name,exam=exam,model=m,seed=s,reference=ref,erosion=erosion,feature=field,error=error))
        print(f'[{i}/{len(rows)}] audited',flush=True)
    def key(r): return (r['filename'],r['exam'],r['model'],int(r['seed']),r['reference'],int(r['erosion']),r['feature'])
    expected={key(r):None if r['error']=='' else float(r['error']) for r in a.read(H1A/'errors.csv')}
    replay={key(r):r['error'] for r in errors if r['model'] in ('G3b','A2_vs_A1')}
    if set(expected)!=set(replay) or any((v is None)!=(replay[k] is None) or (v is not None and not np.isclose(v,replay[k],rtol=0,atol=1e-9)) for k,v in expected.items()):
        raise ValueError('H1a measurement replay mismatch')
    summary=h.summarize_errors(errors,SEEDS)
    matched,contrasts=matched_errors(errors)
    spatial_summary,spatial_contrasts=spatial_report(spatial_rows)
    tmp=output.with_name(output.name+'.building'); tmp.mkdir(parents=True,exist_ok=False)
    tables=dict(features=features,errors=errors,summary=summary,matched_summary=matched,contrasts=contrasts,
                spatial=spatial_rows,spatial_summary=spatial_summary,spatial_contrasts=spatial_contrasts,sources=source_rows)
    for n,table in tables.items(): a.write(tmp/(n+'.csv'),table)
    protocol=dict(test_access=False,exploratory=True,prior_test_exposure=True,models=list(MODELS),seeds=list(SEEDS),
        h1a_protocol_sha256=digest(H1A/'protocol.json'),h1a_replayed=True,context_sha256=context_sha,runs=provenance,
        primary='un-eroded mean_gray and p90_gray absolute error, both readers, complete common cases, exam-balanced',
        contrasts='negative delta_mae favors model; human comparison descriptive, not equivalence',bootstrap=BOOTSTRAP,
        bright='reference cortical P90 inclusive; ties retained; descriptive not clinical; no segmentation change',
        spatial='native ROI; reference-specific; unknown inside manual capsule distinct from known other tissue',
        counterfactual='excluded: G6g as_mean masks not archived',code_sha256={Path(__file__).name:digest(Path(__file__))},
        outputs={n+'.csv':digest(tmp/(n+'.csv')) for n in tables})
    (tmp/'protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False),encoding='utf-8')
    tmp.rename(output)
    for r in matched:
        if r['erosion']==0 and r['feature'] in ('mean_gray','p90_gray'): print(r,flush=True)
    print('H1b:',output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,default=OUT)
    run(p.parse_args().output)


if __name__=='__main__':
    main()
