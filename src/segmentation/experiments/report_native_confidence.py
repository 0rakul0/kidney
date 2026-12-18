"""Aggregate saved validation results. Run from repository root after both arms."""
import csv, hashlib, json, zipfile
from pathlib import Path
import numpy as np

CAP=Path('results/native_capsule_02')
RUNS=[Path(f'results/distill_native_0{i}') for i in range(2,5)]
DEST=Path('docs/experimentos/confianca_nativa')
DEST.mkdir(exist_ok=True,parents=True)

def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with (DEST/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def mean(rows,k):
    return float(np.mean([float(r[k]) for r in rows]))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def compare():
    exams={r['filename']:r['exam_id'] for r in read(CAP/'folds.csv') if r['split']=='val'}
    unique=sorted(set(exams.values()))
    n=len(unique)
    assert n==40 and len(exams)==50
    w=np.random.default_rng(42).multinomial(n,np.ones(n)/n,size=10000)
    ids=[unique.index(e) for e in exams.values()]
    diffs=[]
    def paired(label,old,new,key,oldkey=None):
        def values(rows,k):
            x={r['filename']:float(r[k]) for r in rows}
            assert set(x)==set(exams) and len(rows)==50
            return np.array([x[name] for name in exams])
        a,b=values(old,oldkey or key),values(new,key)
        delta=b-a
        sample=(w@np.bincount(ids,weights=delta))/(w@np.bincount(ids))
        diffs.append(dict(comparison=label,metric=key,before=a.mean(),after=b.mean(),delta=delta.mean(),
                          p025=np.quantile(sample,.025),p975=np.quantile(sample,.975),increased=int((delta>0).sum())))
    cap=read(CAP/'capsule.csv')
    capval=[r for r in cap if r['split']=='val']
    for key in ['iou','dice','missed_cortex','precision','recall']:
        paired('capsula',capval,capval,key,'old_'+key)
    save('capsula.csv',[dict(split=s,**{k:mean([r for r in cap if r['split']==s],k) for k in cap[0] if k not in ['filename','split','fold']}) for s in ['train','val']])
    first={r['filename']:r for r in read(CAP.with_name('native_capsule_01')/'capsule.csv')}
    save('segunda_passagem.csv',[dict(filename=r['filename'],split=r['split'],initial_iou=first[r['filename']]['iou'],
        final_iou=r['iou'],change=float(r['iou'])-float(first[r['filename']]['iou'])) for r in cap if int(r['fallback'])])
    audit=read(CAP/'pseudomasks/audit.csv')
    assert len(audit)==234
    def stats(a):
        return dict(n=len(a),before=mean(a,'dice_before'),after=mean(a,'dice_after'),
                    improved=sum(float(r['change'])>0 for r in a),low_before=sum(float(r['dice_before'])<.5 for r in a),
                    low_after=sum(float(r['dice_after'])<.5 for r in a))
    save('revisao.csv',[stats(audit),stats([r for r in audit if float(r['dice_before'])<.5])])
    metrics=['mean_foreground_iou','mean_foreground_dice','cortex_iou','cortex_dice','medulla_iou',
             'medulla_dice','central_echo_complex_iou','central_echo_complex_dice']
    results={}
    summary=[]
    history=[]
    cases=[]
    names=['anterior','controle','confianca']
    for i,root in enumerate(RUNS):
        if not (root/'summary.json').exists():
            break
        meta=json.loads((root/'protocol.json').read_text())
        if i:
            assert digest(root/'geometry.csv')==digest(CAP/'geometry.csv')
            assert meta['confidence']==(i==2)
        for p in ['unet.pth','deeplab.pth','folds.csv']:
            assert meta['sha256'][p]==json.loads((CAP/'protocol.json').read_text())['sha256'][p]
        best=json.loads((root/'summary.json').read_text())
        assert digest(root/'best.pth')==best['sha256']
        curve=read(root/'history.csv')
        assert len(curve)==6 and int(max(curve[1:],key=lambda r:float(r['mean_foreground_iou']))['epoch'])==best['epoch']
        label=names[i]
        history.extend(dict(run=label,**r) for r in curve)
        summary.append(dict(run=label,**best))
        for e,h in enumerate(curve):
            rows=read(root/f'val_{e}.csv')
            assert len(rows)==50 and set(exams)=={r['filename'] for r in rows}
            for k in metrics+['dice','focal','boundary','combined']:
                assert abs(mean(rows,k)-float(h[k]))<1e-6
            cases.extend(dict(run=label,epoch=e,**r) for r in rows)
            if e==best['epoch']:
                results[label]=rows
        for model in ('unet','deeplab','ensemble'):
            rows=read(root/f'{model}_val.csv')
            if i==2:
                assert rows==results['controle_'+model]
                continue
            results[label+'_'+model]=rows
            if i:
                for k in metrics:
                    paired(model,results['anterior_'+model],rows,k)
        for previous in names[:i]:
            for k in metrics+['dice','focal','boundary']:
                paired(previous+'_'+label,results[previous],results[label],k)
    if (DEST/'filho_fixo.csv').exists():
        fixed=read(DEST/'filho_fixo.csv')
        for k in metrics+['dice','focal','boundary']:
            paired('anterior_fixo',results['anterior'],fixed,k)
            for name in names[1:]:
                if name in results:
                    paired('fixo_'+name,fixed,results[name],k)
    save('diferencas.csv',diffs)
    save('modelos.csv',summary)
    save('epocas.csv',history)
    save('imagens.csv',cases)
    print('cases',len(cases))
    for r in diffs:
        if r['metric'] in ('iou','mean_foreground_iou','missed_cortex'):
            print(*r.values())

if __name__=='__main__':
    compare()

