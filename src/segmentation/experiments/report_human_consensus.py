"""Aggregate matched and full cohorts with paired exam bootstrap."""
from pathlib import Path
import csv,hashlib,json
import numpy as np

D=Path('docs/experimentos/consenso_humano')
D.mkdir(exist_ok=True,parents=True)
R=Path('results')
runs={i:R/f'distill_native_0{i}' for i in [2,5,6,7,8]}
controls=R/'human_consensus_controls'
keys=['mean_foreground_dice','mean_foreground_iou','cortex_dice','cortex_iou','medulla_dice','medulla_iou',
      'central_echo_complex_dice','central_echo_complex_iou']
cort=['cortex_dice','cortex_iou','cortex_precision','cortex_recall']
allkeys=keys+cort[2:]+['dice','focal','boundary','combined','cortex_tversky','background_dice','background_iou','score']

def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(name,rows,dest=D):
    with (dest/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def data(folder,prefix,e):
    rows=read(folder/f'{prefix}_{e}.csv')
    assert len(rows)==len({r['filename'] for r in rows})
    return {r['filename']:r for r in rows}

def collect(runs=runs,dest=D,methods=None):
    dest.mkdir(exist_ok=True,parents=True)
    annotations=read(runs[7]/'annotations.csv')
    exams={r['filename']:r['exam'] for r in annotations if r['split']=='val'}
    both={r['filename'] for r in annotations if r['split']=='val' and int(r['paired'])}
    assert len(exams)==50 and len(both)==49
    agreement=[]
    for split in ['train','val']:
        t=[r for r in annotations if r['split']==split]
        g=[r for r in t if int(r['paired'])]
        agreement.append(dict(split=split,images=len(t),paired=len(g),single=len(t)-len(g),
            pixels=sum(int(r['pixels']) for r in g),disputed=sum(int(r['disputed']) for r in g),
            **{k:np.mean([float(r[k]) for r in g]) for k in ['fraction','dice_1','dice_2','dice_3']}))
    save('anotacoes.csv',agreement,dest)
    history,rows,chosen,raw,training=[],[],{},[],[]
    methods=methods or {2:'aluna02_fixa',5:'anotador1',6:'tversky',7:'probabilistico',8:'concordancia'}
    for i,p in runs.items():
        folder=controls/p.name if i<7 else p
        if not (folder/'annotations.csv').exists() and i>=7:
            continue
        if not folder.exists() or not (p/'history.csv').exists():
            continue
        if i>=7:
            assert digest(p/'annotations.csv')==digest(runs[7]/'annotations.csv')
            baseline=runs.get(5,runs[7])
            assert digest(p/'geometry.csv')==digest(baseline/'geometry.csv')
            for f in ['ensemble_val.csv','unet_val.csv','deeplab_val.csv']+(['val_0.csv'] if 5 in runs else []):
                assert digest(p/f)==digest(baseline/f)
        summary=json.loads((p/'summary.json').read_text()) if (p/'summary.json').exists() else None
        if summary:
            assert digest(p/'best.pth')==summary['sha256']
            chosen[i]=summary['epoch']
        curve=read(p/'history.csv')
        if i!=2:
            training.extend(dict(model=methods[i],**r) for r in curve)
        for h in curve:
            e=int(h['epoch'])
            if i<7 and e!=chosen[i]:
                continue
            a,b,s=[data(folder,prefix,e) for prefix in ['val','reader2','soft']]
            assert set(a)==set(b)==set(exams) and set(s)==both
            if i!=2:
                assert abs(np.mean([float(r['mean_foreground_iou']) for r in a.values()])-float(h['mean_foreground_iou']))<1e-5
            for cohort,sample,cols in [('A1_50',a,allkeys),('A1_49',a,allkeys),('A2_49',b,allkeys),
                                     ('soft_49',s,keys),('A2_cortex_50',b,cort)]:
                names=sorted(both if cohort.endswith('49') else exams)
                table=np.array([[float(sample[name][k]) for k in cols] for name in names])
                assert np.isfinite(table).all()
                hdr=dict(model=methods[i],epoch=e,reference=cohort)
                history.append(dict(**hdr,n=len(names),exams=len(set(exams[x] for x in names)),**dict(zip(cols,table.mean(0)))))
                rows.extend(dict(**hdr,filename=name,exam=exams[name],**dict(zip(cols,t))) for name,t in zip(names,table))
                if e==chosen.get(i):
                    raw.append((i,cohort,names,cols,table))
    save('epocas.csv',history,dest)
    save('treino.csv',training,dest)
    save('imagens.csv',rows,dest)
    save('comparacao.csv',[r for r in history if r['epoch']==chosen.get(next(i for i,v in methods.items() if v==r['model']))],dest)
    results=[]
    for i,cohort,names,cols,table in raw:
        if i<7:
            continue
        groups=sorted(set(exams[x] for x in names))
        n=len(groups)
        ids=[groups.index(exams[x]) for x in names]
        weights=np.random.default_rng(42).multinomial(n,np.ones(n)/n,size=10000)
        w=weights[:,ids].astype(float)
        w/=w.sum(1,keepdims=True)
        for j,ref,other,_,control in raw:
            if ref!=cohort or j>=i:
                continue
            assert names==other
            delta=table-control
            ci=np.quantile(w@delta,[.025,.975],axis=0)
            for k,key in enumerate(cols):
                results.append(dict(control=methods[j],model=methods[i],reference=cohort,metric=key,n=len(names),exams=n,
                    before=control[:,k].mean(),after=table[:,k].mean(),delta=delta[:,k].mean(),
                    p025=ci[0,k],p975=ci[1,k],increased=int((delta[:,k]>0).sum())))
    if results:
        save('diferencas.csv',results,dest)
    print(chosen,len(rows),len(results))

if __name__=='__main__':
    collect()
