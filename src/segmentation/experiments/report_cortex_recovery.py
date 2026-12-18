"""Consolidate the capsule, review and native cortex loss comparisons."""
import csv,json,hashlib
from pathlib import Path
import numpy as np

D=Path('docs/experimentos/cortex_nativo')
caps={i:Path(f'results/native_capsule_0{i}') for i in [2,3,4,5]}
runs={i:Path(f'results/distill_native_0{i}') for i in [5,6]}

def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def avg(rows,k):
    return float(np.mean([float(r[k]) for r in rows]))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run():
    exams={r['filename']:r['exam_id'] for r in read(caps[4]/'folds.csv') if r['split']=='val'}
    unique=sorted(set(exams.values()))
    n=len(unique)
    assert n==40 and len(exams)==50
    w=np.random.default_rng(42).multinomial(n,np.ones(n)/n,size=10000)
    ids=[unique.index(e) for e in exams.values()]
    diffs=[]
    def paired(label,old,new,keys):
        def values(rows,k):
            x={r['filename']:float(r[k]) for r in rows}
            assert set(x)==set(exams) and len(rows)==50
            return np.array([x[name] for name in exams])
        for k in keys:
            a,b=values(old,k),values(new,k)
            delta=b-a
            sample=(w@np.bincount(ids,weights=delta))/(w@np.bincount(ids))
            diffs.append(dict(comparison=label,metric=k,before=a.mean(),after=b.mean(),delta=delta.mean(),
                       p025=np.quantile(sample,.025),p975=np.quantile(sample,.975),increased=int((delta>0).sum())))
    ck=['iou','dice','precision','recall','missed_cortex','bce','focal','dice_loss','boundary']
    capdata=[]
    pseudo=[]
    for i,p in caps.items():
        rows=read(p/'capsule.csv')
        assert len(rows)==284
        for split in ['train','val']:
            group=[r for r in rows if r['split']==split]
            capdata.append(dict(version=i,split=split,n=len(group),**{k:avg(group,k) for k in ck}))
        if i==2:
            base=group
        else:
            paired(f'capsula_02_0{i}',base,group,ck)
        if i==3:
            continue
        masks=read(p/'pseudomasks/review.csv')
        assert len(masks)==234
        if i==2:
            low={r['filename'] for r in masks if float(r['manual_cortex_dice'])<.5}
            assert len(low)==33
        for cohort in [masks,[r for r in masks if r['filename'] in low]]:
            pseudo.append(dict(version=i,n=len(cohort),low=sum(float(r['manual_cortex_dice'])<.5 for r in cohort),
                    empty=sum(int(r['cortex_pixels'])==0 for r in cohort),
                    **{k:avg(cohort,k) for k in masks[0] if k.startswith(('manual_','teachers_'))}))
    save('capsulas.csv',capdata)
    save('pseudomascaras.csv',pseudo)
    keys=['mean_foreground_iou','mean_foreground_dice','cortex_iou','cortex_dice','cortex_recall','cortex_precision',
        'medulla_iou','medulla_dice','central_echo_complex_iou','central_echo_complex_dice',
        'dice','focal','boundary','combined','cortex_tversky']
    fixed={i:read(D/f'fixo_0{i}.csv') for i in [2,3,4]}
    for k in [3,4]:
        paired(f'fixo_02_0{k}',fixed[2],fixed[k],keys)
    bests={}
    cases=[]
    epochs=[]
    models=[]
    for i,p in runs.items():
        if not (p/'summary.json').exists():
            continue
        summary=json.loads((p/'summary.json').read_text())
        proto=json.loads((p/'protocol.json').read_text())
        assert proto['cortex_weight']==(0 if i==5 else .3)
        assert digest(p/'geometry.csv')==digest(caps[4]/'geometry.csv')
        assert digest(p/'best.pth')==summary['sha256']
        curve=read(p/'history.csv')
        assert len(curve)==6 and summary['epoch']==int(max(curve[1:],key=lambda r:float(r['mean_foreground_iou']))['epoch'])
        for r in curve:
            data=read(p/('val_'+r['epoch']+'.csv'))
            assert len(data)==50 and {x['filename'] for x in data}==set(exams)
            for k in keys:
                assert abs(avg(data,k)-float(r[k]))<1e-6
            epochs.append(dict(run=i,**r))
            cases.extend(dict(run=i,epoch=r['epoch'],**x) for x in data)
            if int(r['epoch'])==summary['epoch']:
                bests[i]=data
        models.append(dict(run=i,**summary))
        paired('fixo04_filho0'+str(i),fixed[4],bests[i],keys)
        paired('referencia_filho0'+str(i),fixed[2],bests[i],keys)
    if 6 in bests:
        for f in ['ensemble_val.csv','deeplab_val.csv','unet_val.csv','val_0.csv']:
            assert digest(runs[5]/f)==digest(runs[6]/f)
        paired('controle_tversky',bests[5],bests[6],keys)
    if cases:
        save('imagens.csv',cases)
        save('epocas.csv',epochs)
        save('modelos.csv',models)
    save('diferencas.csv',diffs)
    print(len(cases),'cases')
    for r in diffs:
        if r['comparison']=='controle_tversky' and r['metric'] in keys[:6]:
            print(*r.values())

if __name__=='__main__':
    run()
