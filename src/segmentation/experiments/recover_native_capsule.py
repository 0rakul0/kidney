"""Native OOF recovery using soft overlap and flip consistency, without label selection."""
import json,shutil,time
from pathlib import Path
import cv2,numpy as np,torch
from .native_capsule import Capsule,assess,OUT as RAW
from .native_capsule_fallback import OUT as BASE
from . import train_oof_resolutions as o
from . import distill_native_inner as d

OUT=BASE.with_name('native_capsule_03')

def component(p):
    return o.pipe.keep_largest_component(p>=.4)>0

def quality(a,b):
    p=(a+b)/2
    m=component(p)
    soft=2*p[m].sum()/max(1,p.sum()+m.sum())
    flip=2*((a>=.4)&(b>=.4)).sum()/max(1,(a>=.4).sum()+(b>=.4).sum())
    return m,float((soft+flip)/2)

def decide(m,q,n,s):
    if m.mean()<.01 and n.sum()>m.sum():
        return 'replace'
    if q<.87 and s>q+.03 and n.mean()>.01:
        return 'replace' if q<.65 else 'blend'
    return 'keep'

@torch.inference_mode()
def predict(net,x):
    return [t[0,0].cpu().numpy() for t in (net(x).sigmoid(),net(x.flip(3)).sigmoid().flip(3))]

def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    o.set_seed(42)
    o.audit()
    OUT.mkdir(exist_ok=False)
    for f in RAW.glob('fold*'):
        shutil.copy(f,OUT)
    for split in ['train','val']:
        (OUT/split).mkdir()
    proto=json.loads((RAW/'protocol.json').read_text())
    proto.update(recovery='confidence and flip agreement',recovery_sha256=d.digest(Path(__file__)))
    (OUT/'protocol.json').write_text(json.dumps(proto,indent=2))
    rows=[]
    for fold in range(3):
        net=Capsule()
        state=torch.load(RAW/f'fold_{fold}.pth',map_location='cpu',weights_only=True)
        net.load_state_dict(state)
        net.to('cuda',memory_format=torch.channels_last).eval()
        alt=Capsule().cuda()
        for r in o.read_csv(BASE/'capsule.csv'):
            if int(r['fold'])!=fold:
                continue
            name=r['filename']
            img=o.pipe.read_gray(o.FULL/'images'/name)
            x=torch.from_numpy(cv2.createCLAHE(2.,(8,8)).apply(img))[None,None].cuda().float()/255
            t=time.perf_counter()
            a,b=predict(net,x)
            m,q=quality(a,b)
            original=o.pipe.read_gray(RAW/r['split']/name)>0
            p=(a+b)/2
            action='keep'
            s=None
            if q<.87 or m.mean()<.01:
                alt.load_state_dict(state)
                u,v=predict(alt.train(),x)
                n,s=quality(u,v)
                action=decide(m,q,n,s)
                if action=='replace':
                    p=(u+v)/2
                elif action=='blend':
                    p=(a+b+u+v)/4
            result=original if action=='keep' else component(p)
            ms=1000*(time.perf_counter()-t)
            assert result.shape==img.shape and cv2.imwrite(str(OUT/r['split']/name),result.astype('uint8')*255)
            target,y,_=o.labels(name)
            ce=-(y*np.log(p.clip(1e-7))+(~y)*np.log((1-p).clip(1e-7)))
            sdf=o.distances(y.astype('uint8'))[0]
            rows.append(dict(filename=name,split=r['split'],fold=fold,ms=ms,confidence=q,alternative=s,action=action,
                previous_iou=r['iou'],previous_dice=r['dice'],previous_missed=r['missed_cortex'],
                changed=int(not np.array_equal(result,o.pipe.read_gray(BASE/r['split']/name)>0)),
                dice_loss=1-2*(p*y).sum()/(p.sum()+y.sum()),boundary=(sdf*p).mean(),
                focal=((1-np.exp(-ce))**2*ce).mean(),bce=ce.mean(),**assess(result,y,target==1)))
        o.write_csv(OUT/'capsule.csv',rows)
        print(fold,len(rows),flush=True)
    for split in ['train','val']:
        group=[r for r in rows if r['split']==split]
        print(split,{k:float(np.mean([float(r[k]) for r in group])) for k in ['previous_iou','iou','previous_missed','missed_cortex','changed']})
    assert len(rows)==284
    o.load_cases(OUT)

if __name__=='__main__':
    run()

