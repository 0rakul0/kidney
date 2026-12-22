"""G6h.2b, H2b and H3a: frozen development-only audits (no retraining)."""
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from . import cortical_next as core

OUT = dict(recovery=Path('results/family_g_12'), h2b=Path('results/family_h_04'), h3=Path('results/family_h_05'))
G11 = Path('results/family_g_11')
H2A = Path('results/family_h_03')


class Archive:
    """Same validation sources as H2a; exact hashes, no test pixels."""
    def __init__(self):
        from . import h1_cortical_audit as a, h1b_cortical_audit as b
        from . import train_oof_resolutions as o, human_consensus as human
        from . import g6h_supervision as stats
        self.a,self.b,self.o,self.human,self.stats=a,b,o,human,stats
        self.p=a.load(b.OUT/'protocol.json'); h1=a.load(b.H1A/'protocol.json'); p=self.p
        if (p['models']!=list(b.MODELS) or p['seeds']!=list(b.SEEDS) or p['test_access'] is not False
                or p['h1a_replayed'] is not True or p['h1a_protocol_sha256']!=a.digest(b.H1A/'protocol.json')
                or h1['test_access'] is not False): raise ValueError('Unexpected H1 protocol')
        for root,protocol in ((b.OUT,p),(b.H1A,h1)):
            for name,sha in protocol['outputs'].items():
                if Path(name).name!=name or a.digest(root/name)!=sha: raise ValueError('Changed H1 output '+name)
        o.audit(); self.rows=a.validation_manifest(o.ROOT); names={r['filename'] for r in self.rows}
        self.src=a.index(a.read(b.H1A/'sources.csv'))
        if set(self.src)!=names: raise ValueError('Changed H1a cohort')
        sources=a.read(b.OUT/'sources.csv'); self.hashes={(r['model'],int(r['seed']),r['filename']):r for r in sources}
        if len(self.hashes)!=len(sources) or set(self.hashes)!={(m,s,n) for m in b.MODELS for s in b.SEEDS for n in names}:
            raise ValueError('Changed H1b mask cohort')
        archives={s:a.baseline(s,names) for s in b.SEEDS}
        if h1['archives']!=[archives[s][3] for s in b.SEEDS]: raise ValueError('Changed baseline archive')
        self.folders={('G3b',s):archives[s][0]/'masks' for s in b.SEEDS}
        if b.verify_seal(b.G6G/'context')!=p['context_sha256']: raise ValueError('Changed context')
        for m in b.MODELS[1:]:
            for s in b.SEEDS:
                folder=b.G6G/f'{m}_s{s}'; rec=next(r for r in p['runs'] if r['model']==m and r['seed']==s)
                if b.verify_seal(folder)!=rec['run_seal_sha256']: raise ValueError('Changed G6g archive')
                self.folders[m,s]=folder/'exports'/'masks'
        self.indices={r['filename']:i for i,r in enumerate(a.read(a.SOURCE/'folds.csv'))}
        self.models=tuple(b.MODELS); self.seeds=tuple(b.SEEDS)
        self.provenance=dict(h1a_sha256=a.digest(b.H1A/'protocol.json'),h1b_sha256=a.digest(b.OUT/'protocol.json'),
            source_sha256=a.digest(a.SOURCE/'folds.csv'),test_access=False,exploratory=True,prior_test_exposure=True,
            seeds=list(self.seeds),validation_images=50,paired_images=49,aggregation='seed/reader means then equal exam weight',
            code_sha256={Path(f).name:a.digest(Path(f)) for f in (__file__,core.__file__,core.h2.__file__,a.__file__,b.__file__,a.h.__file__,stats.__file__,o.__file__)})

    def cases(self):
        a,o=self.a,self.o; paired_count=0
        for row in self.rows:
            n,e=row['filename'],row['exam_id']; record=self.src[n]
            image=o.pipe.read_gray(o.FULL/'images'/n); cap=o.pipe.read_gray(a.SOURCE/'val'/n)>0
            y,ca,_=o.labels(n,1); z,cb,_=o.labels(n,2)
            paired=all((z==k).any() for k in (1,2,3)); paired_count+=int(paired)
            expected=dict(exam=e,image_sha256=a.bytes_hash(image),a1_sha256=a.bytes_hash(y),a2_sha256=a.bytes_hash(z),
                          predicted_capsule_sha256=a.bytes_hash(cap),paired=str(int(paired)))
            if any(record[k]!=v for k,v in expected.items()) or row['full_sha256']!=expected['image_sha256']:
                raise ValueError('Changed original source '+n)
            if image.dtype!=np.uint8 or any(x.shape!=image.shape for x in (cap,y,z,ca,cb)) or not all((y==k).any() for k in (1,2,3)):
                raise ValueError('Invalid source '+n)
            readers=[('A1',y,ca)]+([('A2',z,cb)] if paired else [])
            maps={('A1',0):y}
            if paired: maps['A2',0]=z
            for (m,s),folder in self.folders.items():
                pred=o.pipe.read_gray(folder/n); rec=self.hashes[m,s,n]
                if pred.shape!=image.shape or not np.isin(pred,[0,1,2,3]).all() or np.any((pred>0)&~cap) or rec['exam']!=e or a.bytes_hash(pred)!=rec['mask_sha256']:
                    raise ValueError('Changed prediction '+n)
                maps[m,s]=pred
            yield n,e,image,cap,maps,readers
        if paired_count!=49: raise ValueError('Unexpected paired-reader count')


def publish(ar,out,tables,protocol,preview=None):
    a,b=ar.a,ar.b
    if out.exists():
        if a.load(out/'protocol.json')!=protocol: raise ValueError('Existing output protocol differs: '+str(out))
        b.verify_seal(out); print('Verified',out,flush=True); return
    tmp=out.with_name(out.name+'.building'); tmp.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items(): a.write(tmp/(name+'.csv'),rows)
    if preview is not None:
        import cv2
        if not cv2.imwrite(str(tmp/'preview.png'),preview): raise OSError('Cannot write preview')
    (tmp/'protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False),encoding='utf-8')
    (tmp/'complete.json').write_text(json.dumps({'sha256':{p.name:a.digest(p) for p in sorted(tmp.iterdir())}},indent=2),encoding='utf-8')
    tmp.rename(out); print('Saved',out,flush=True)


def errors_for(measured,models,seeds,fields,n,e,erosion,paired):
    """One reader-specific error per feature, human disagreement once."""
    pairs=[(m,s,'A1_50',(m,s),('A1',0)) for m in models for s in seeds]
    if paired:
        pairs += [(m,s,'A2_49',(m,s),('A2',0)) for m in models for s in seeds]
        pairs += [('A2_vs_A1',0,'paired_49',('A2',0),('A1',0))]
    for m,s,ref,p,r in pairs:
        for field in fields:
            x,y=measured[p][field],measured[r][field]
            yield dict(filename=n,exam=e,model=m,seed=s,reference=ref,erosion=erosion,feature=field,
                       error=float(x-y) if x is not None and y is not None else None)


def method_comparisons(ar,errors):
    """Paired change of MAE between methods on their common cases, not their separate coverages."""
    idx={(r['model'],r['seed'],r['reference'],r['exam'],r['filename'],r['erosion'],r['feature']):r['error'] for r in errors}
    if len(idx)!=len(errors): raise ValueError('Duplicate method error')
    out=[]
    for comparison,_ in core.h2.COMPARISONS:
        for erosion in (0,1):
            for metric in core.h2.METRICS:
                for model in (*ar.models,'A2_vs_A1'):
                    seeds=(0,) if model=='A2_vs_A1' else ar.seeds
                    refs=('paired_49',) if model=='A2_vs_A1' else ('A1_50','A2_49')
                    cases=sorted({(e,n) for m,s,r,e,n,er,f in idx if m==model and s==seeds[0] and r==refs[-1] and er==erosion and f==f'{comparison}__global__{metric}'})
                    for candidate,control in (('near_02','matched_rows'),('near_05','matched_rows'),('near_05','near_02'),('near_02','global'),('near_05','global')):
                        vals=[]; exams=[]
                        for e,n in cases:
                            x=[[idx[model,s,r,e,n,erosion,f'{comparison}__{method}__{metric}'] for s in seeds for r in refs] for method in (candidate,control)]
                            if any(v is None for a in x for v in a): continue
                            vals.append(float(np.mean(np.abs(x[0]))-np.mean(np.abs(x[1])))); exams.append(e)
                        mean,lo,hi=ar.stats.exam_stats(vals,exams)
                        out.append(dict(model=model,comparison=comparison,erosion=erosion,metric=metric,method=candidate,control=control,
                            n_images=len(cases),n_valid_images=len(vals),n_valid_exams=len(set(exams)),delta_mae=mean,p025=lo,p975=hi))
    return out


def h2b(ar,out):
    a,b=ar.a,ar.b
    seal=b.verify_seal(H2A); p=a.load(H2A/'protocol.json')
    if p['test_access'] is not False or p['h1b_sha256']!=ar.provenance['h1b_sha256'] or p['seeds']!=list(ar.seeds):
        raise ValueError('Unexpected H2a protocol')
    old=a.read(H2A/'features.csv')
    def key(r): return (r['filename'],r['model'],int(r['seed']),r['comparison'],int(r['erosion']),r['method'])
    archived={key(r):r for r in old}; seen=set()
    if len(archived)!=len(old): raise ValueError('Duplicate H2a row')
    features=[]; errors=[]
    for i,(n,e,image,cap,maps,readers) in enumerate(ar.cases(),1):
        for erosion in (0,1):
            for comparison,label in core.h2.COMPARISONS:
                measured={}
                for (m,s),mask in maps.items():
                    for d in core.adaptive(image,mask,label,cap,erosion):
                        r=dict(filename=n,exam=e,model=m,seed=s,comparison=comparison,erosion=erosion,**d)
                        if d['method'] in core.h2.METHODS:
                            k=key(r); previous=archived[k]
                            for field in previous:
                                if field in ('filename','exam','model','comparison','method','status'):
                                    same=previous[field]==str(r[field])
                                else:
                                    same=(previous[field]=='' and r[field] is None) or (previous[field]!='' and r[field] is not None and np.isclose(float(previous[field]),float(r[field]),rtol=0,atol=1e-9))
                                if not same: raise ValueError('H2a replay mismatch '+n+' '+field)
                            seen.add(k)
                        features.append(r)
                        measured.setdefault((m,s),{}).update({f'{comparison}__{d["method"]}__{f}':d[f] for f in core.h2.METRICS})
                errors.extend(errors_for(measured,ar.models,ar.seeds,tuple(next(iter(measured.values()))),n,e,erosion,len(readers)==2))
        print(f'[{i}/50] H2b',flush=True)
    if seen!=set(archived): raise ValueError('Incomplete H2a replay')
    matched,contrasts=b.matched_errors(errors)
    coverage=Counter((r['model'],r['seed'],r['comparison'],r['erosion'],r['method'],r['status']) for r in features)
    def split(rows):
        for r in rows:
            d=dict(r); c,m,f=d.pop('feature').split('__'); yield dict(comparison=c,method=m,metric=f,**d)
    tables=dict(features=features,errors=list(split(errors)),matched_summary=list(split(matched)),contrasts=list(split(contrasts)),
        summary=list(split(a.h.summarize_errors(errors,ar.seeds,bootstrap=10000))),method_contrasts=method_comparisons(ar,errors),
        coverage=[dict(zip(('model','seed','comparison','erosion','method','status'),k),n_images=v) for k,v in sorted(coverage.items())])
    protocol=dict(**ar.provenance,stage='H2b',models=list(ar.models),h2a_seal_sha256=seal,h2a_replayed=True,
        methods=list(core.METHODS),tolerances=dict(core.NEAR),primary='near_02 ratio_pct erosion 1; both comparisons; near_05 sensitivity',
        matching='greedy row capacity; exact first then closest; negative then positive offsets; no reuse; not maximum flow',
        depth='same predicted capsule height all models/readers; image rows, not acoustic depth',bootstrap=10000)
    publish(ar,out,tables,protocol)


def preview_image(image,labels,sectors):
    import cv2
    original=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR); roi=labels==1
    region=original.copy(); colors=np.array([[0,0,0],[84,174,241],[151,210,95],[209,138,136]],np.uint8)
    region[roi]=(original[roi].astype(float)*.3+colors[sectors[roi]]*.7).astype(np.uint8)
    gray=np.full_like(original,30); gray[roi]=cv2.applyColorMap(image,cv2.COLORMAP_VIRIDIS)[roi]
    panels=[]
    for title,p in [('Original',original),('Geometric thirds (1 / 2 / 3)',region),('Cortical intensity (not disease)',gray)]:
        h,w=p.shape[:2]; scale=min(1,640/w,640/h); p=cv2.resize(p,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA) if scale<1 else p
        canvas=np.zeros((p.shape[0]+64,p.shape[1],3),np.uint8); canvas[32:32+p.shape[0]]=p
        cv2.putText(canvas,title,(4,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
        if title.startswith('Cortical intensity') and p.shape[1]>=80:
            width=p.shape[1]-32; bar=np.linspace(0,255,width,dtype=np.uint8)[None].repeat(8,axis=0)
            canvas[-27:-19,16:16+width]=cv2.applyColorMap(bar,cv2.COLORMAP_VIRIDIS)
            cv2.putText(canvas,'0',(16,canvas.shape[0]-4),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
            cv2.putText(canvas,'255',(p.shape[1]-40,canvas.shape[0]-4),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
        panels.append(canvas)
    return np.hstack(panels)


def h3(ar,out):
    a,b=ar.a,ar.b; features=[]; errors=[]; geometry=[]; preview=None; example=None
    fields=('area_px','area_fraction','mean_gray','p90_gray','std_gray','entropy_bits','glcm_contrast')
    for i,(n,e,image,cap,maps,readers) in enumerate(ar.cases(),1):
        sector,meta=core.sectors(cap); geometry.append(dict(filename=n,exam=e,**meta))
        measured={}
        for (m,s),labels in maps.items():
            d={}
            for j,v in core.sector_values(image,labels,sector,a.h.describe):
                features.append(dict(filename=n,exam=e,model=m,seed=s,sector=j,**v))
                d.update({f'sector_{j}__{k}':v[k] for k in fields})
            measured[m,s]=d
        errors.extend(errors_for(measured,ar.models,ar.seeds,tuple(next(iter(measured.values()))),n,e,0,len(readers)==2))
        if preview is None and meta['status']=='ok':
            preview=preview_image(image,maps[core.BASE,ar.seeds[0]],sector); example=n
        print(f'[{i}/50] H3a',flush=True)
    matched,contrasts=b.matched_errors(errors)
    def split(rows):
        for r in rows:
            d=dict(r); s,f=d.pop('feature').split('__'); yield dict(sector=s,metric=f,**d)
    protocol=dict(**ar.provenance,stage='H3a',models=list(ar.models),primary='regional mean_gray and p90_gray in 3 shared geometric thirds',
        geometry='PCA major axis of predicted capsule; sign largest abs component positive; extent thirds; out-of-extent assigned nearest end',
        geometry_min_pixels=32,geometry_min_axis_ratio=1.1,geometry_min_extent_px=6,erosion=0,
        interpretation='image-relative thirds, not confirmed poles; unknown or insufficient geometry unavailable; no clinical threshold or extrapolation',
        bootstrap=10000,preview_case=example,preview_model=core.BASE,preview_seed=ar.seeds[0],preview_rule='first valid geometry by sorted validation filename; local only')
    publish(ar,out,dict(regions=features,geometry=geometry,errors=list(split(errors)),matched_summary=list(split(matched)),
        contrasts=list(split(contrasts))),protocol,preview)


def recovery(ar,out):
    a,b,o=ar.a,ar.b,ar.o; stats=ar.stats
    diagnostic=G11/'diagnostic_g6h2a'; diag_seal=b.verify_seal(diagnostic)
    report=G11/'report_42_123_2026'; report_seal=b.verify_seal(report)
    report_protocol=a.load(report/'protocol.json')
    if a.load(diagnostic/'protocol.json')['report_seal_sha256']!=report_seal or report_protocol['h1b_sha256']!=ar.provenance['h1b_sha256']:
        raise ValueError('Changed H1c/diagnostic provenance')
    d=a.read(diagnostic/'diagnosis.csv')
    if len(d)!=6 or any(int(r['selected_epoch'])!=0 or int(r['changed_pixels'])!=0 or int(r['epochs_with_gain'])!=0 for r in d):
        raise ValueError('G6h1 outcome differs from planned recovery premise')
    caches={}; seals={}
    for seed in ar.seeds:
        folder=G11/f'logits_s{seed}'; seals[str(seed)]=b.verify_seal(folder); p=a.load(folder/'protocol.json')
        prior=next(r for r in ar.p['runs'] if r['model']==core.BASE and r['seed']==seed)
        expected=dict(seed=seed,h1b_sha256=ar.provenance['h1b_sha256'],source_sha256=ar.provenance['source_sha256'],
                      context_sha256=ar.p['context_sha256'],run_seal_sha256=prior['run_seal_sha256'],adapter_sha256=prior['adapter_sha256'],test_access=False)
        if any(p.get(k)!=v for k,v in expected.items()): raise ValueError('Changed frozen cache')
        for name,sha in p['code_sha256'].items():
            if Path(name).name!=name or a.digest(Path(__file__).with_name(name))!=sha: raise ValueError('Changed frozen cache code')
        for arm in ('G6h1_legacy','G6h1_masked'):
            run=G11/f'{arm}_s{seed}'; rec=dict(model=arm,seed=seed,seal_sha256=b.verify_seal(run))
            if rec not in report_protocol['runs'] or a.load(run/'protocol.json')['cache_sha256']!=seals[str(seed)]:
                raise ValueError('Cache does not match completed G6h1 runs')
        caches[seed]=folder
    geo=[]; details=[]; panel=[]; mae=[]; bias=[]; errors=[]
    fields=('mean_gray','p90_gray','std_gray','area_px','entropy_bits','glcm_contrast')
    def item(m,s,e,n,ref,k,v): return dict(model=m,seed=s,exam=e,filename=n,reference=ref,metric=k,value=v)
    for i,(n,e,image,cap,maps,readers) in enumerate(ar.cases(),1):
        crop,shape=o.dimensions(cap); idx=ar.indices[n]
        ref_features={r:a.h.describe(image,y==1) for r,y,_ in readers}
        for seed in ar.seeds:
            base=maps[core.BASE,seed]; z=np.load(caches[seed]/f'{idx}.npy',allow_pickle=False)
            if z.dtype!=np.float32 or z.shape!=(4,*shape) or int(cap[crop].sum())!=int(cap.sum()): raise ValueError('Invalid native cache shape '+n)
            candidates,radius=core.recover(z,base[crop],cap[crop])
            for m,c in candidates.items():
                pred=base.copy(); pred[crop]=c
                if not np.array_equal(pred[base>0],base[base>0]) or np.any(pred[~cap]): raise ValueError('Non-selective change')
                scores=[('A1_50',o.pipe.metrics(pred,readers[0][1]))]
                if len(readers)==2: scores += [('A2_49',o.pipe.metrics(pred,readers[1][1])),('soft_49',ar.human.score_pair(pred,readers[0][1],readers[1][1]))]
                for ref,sc in scores:
                    for region in ('cortex','medulla','central_echo_complex','mean_foreground'):
                        for metric in ('dice','iou'):
                            k=region+'_'+metric; geo.append(item(m,seed,e,n,ref,k,float(sc[k])))
                measured=a.h.describe(image,pred==1); er={}
                for reader,y,manual in readers:
                    d=core.additions(base,pred,y,manual,cap); spatial=b.spatial(image,pred,y,cap,manual)
                    details.append(dict(model=m,seed=seed,filename=n,exam=e,reader=reader,radius_px=radius,**d,
                        recall_all=spatial['recall_all'],recall_bright=spatial['recall_bright'],recall_other=spatial['recall_other']))
                    for k in ('recovered_fraction','oracle_fraction','known_wrong_fraction'):
                        panel.append(item(m,seed,e,n,reader,k,d[k]))
                    for k in ('recall_all','recall_bright','recall_other'):
                        panel.append(item(m,seed,e,n,reader,k,spatial[k]))
                    er[reader]=a.h.pair_error(measured,ref_features[reader]); errors.extend(item(m,seed,e,n,reader,k,er[reader][k]) for k in fields)
                if len(readers)==2:
                    for k in fields:
                        v=[er[r][k] for r in ('A1','A2')]; ok=all(t is not None for t in v)
                        mae.append(item(m,seed,e,n,'paired_49',k,float(np.mean(np.abs(v))) if ok else None))
                        bias.append(item(m,seed,e,n,'paired_49',k,float(np.mean(v)) if ok else None))
                        if m==core.BASE:
                            h=a.h.pair_error(ref_features['A2'],ref_features['A1'])[k]
                            mae.append(item('A2_vs_A1',seed,e,n,'paired_49',k,abs(h) if h is not None else None))
        print(f'[{i}/50] G6h.2b',flush=True)
    models=core.RECOVERY_MODELS; pairs=tuple((m,core.BASE) for m in models[1:])
    gs,gc=stats.panel(geo,models,ar.seeds,pairs); ss,sc=stats.panel(panel,models,ar.seeds,pairs)
    ms,mc=stats.panel(mae,(*models,'A2_vs_A1'),ar.seeds,(*pairs,*[(m,'A2_vs_A1') for m in models]))
    bs,bc=stats.panel(bias,models,ar.seeds,pairs)
    # Precision/unknown only on images with additions; coverage explicitly retained, not compared to baseline.
    additions=[]
    for reader in ('A1','A2'):
        for m in models[1:]:
            for field in ('precision_known','unknown_fraction','add_px'):
                rows=[r for r in details if r['reader']==reader and r['model']==m]; grouped=defaultdict(list)
                for r in rows: grouped[r['exam'],r['filename']].append(r[field])
                valid=[(e,float(np.mean(v))) for (e,_),v in sorted(grouped.items()) if len(v)==len(ar.seeds) and all(x is not None for x in v)]
                mean,lo,hi=stats.exam_stats([v for e,v in valid],[e for e,v in valid]); additions.append(dict(model=m,reader=reader,metric=field,
                    n_images=len(grouped),n_valid_images=len(valid),n_valid_exams=len({e for e,v in valid}),mean=mean,p025=lo,p975=hi))
    protocol=dict(**ar.provenance,stage='G6h.2b',models=list(models),diagnostic_seal_sha256=diag_seal,cache_seals=seals,
        margins=dict(core.MARGINS),radius='clip(round(.08*sqrt(capsule_area/pi)),1,16) pixels; distance to original cortical mask',
        policy='only predicted zero inside predicted capsule; cortex logit >= medulla and CEC; background-cortex <= margin; no intensity gate',
        selection='none; fixed exploratory sensitivity grid; no checkpoint promotion or training',oracle='all reference cortex in predicted-zero intracapsular pool; reference only, not estimator',
        primary='soft cortical IoU, added known/unknown pixels, mean and P90 MAE; no multiple-testing correction',bootstrap=10000)
    publish(ar,out,dict(geometry_summary=gs,geometry_contrasts=gc,spatial_summary=ss,spatial_contrasts=sc,addition_summary=additions,
        additions=details,matched_summary=ms,contrasts=mc,bias_summary=bs,bias_contrasts=bc,errors=errors,metrics=geo),protocol)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=('all','recovery','h2b','h3'),default='all')
    args=p.parse_args(); ar=Archive()
    stages=('h2b','h3','recovery') if args.stage=='all' else (args.stage,)
    for stage in stages: {'recovery':recovery,'h2b':h2b,'h3':h3}[stage](ar,OUT[stage])


if __name__=='__main__': main()
