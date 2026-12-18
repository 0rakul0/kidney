"""Re-evaluate small capsule predictions with per-image normalization."""
import shutil,json,time
import cv2,torch
import numpy as np
from .native_capsule import OUT as RAW, Capsule, assess
from . import train_oof_resolutions as o
from . import distill_native_inner as d

OUT=RAW.with_name('native_capsule_02')

def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=False)
    for f in [*RAW.glob('fold*'),RAW/'protocol.json']:
        shutil.copy(f,OUT)
    for split in ['train','val']:
        shutil.copytree(RAW/split,OUT/split)
    proto=json.loads((OUT/'protocol.json').read_text())
    proto.update(small_area_fraction=.03,fallback='single-image BN, mean horizontal TTA, threshold 0.4, retain larger component')
    (OUT/'protocol.json').write_text(json.dumps(proto,indent=2))
    rows=o.read_csv(RAW/'capsule.csv')
    for r in rows:
        name=r['filename']
        path=OUT/r['split']/name
        old=o.pipe.read_gray(path)>0
        r['fallback']=0
        if old.mean()>=.03:
            continue
        img=o.pipe.read_gray(o.FULL/'images'/name)
        x=torch.from_numpy(cv2.createCLAHE(2.,(8,8)).apply(img))[None,None].cuda().float()/255
        net=Capsule()
        net.load_state_dict(torch.load(OUT/('fold_'+r['fold']+'.pth'),map_location='cpu',weights_only=True))
        net.cuda().train()
        with torch.inference_mode():
            t=time.perf_counter()
            p=(net(x).sigmoid()+net(x.flip(3)).sigmoid().flip(3))[0,0].cpu().numpy()/2
            m=o.pipe.keep_largest_component(p>=.4)>0
            r['ms']=float(r['ms'])+1000*(time.perf_counter()-t)
        if m.sum()<=old.sum():
            continue
        target,y,_=o.labels(name)
        ce=-(y*np.log(p.clip(1e-7))+(~y)*np.log((1-p).clip(1e-7)))
        sdf=o.distances(y.astype('uint8'))[0]
        print(name,old.sum(),m.sum(),r['iou'],assess(m,y,target==1)['iou'],flush=True)
        r.update(fallback=1,dice_loss=1-2*(p*y).sum()/(p.sum()+y.sum()),boundary=(sdf*p).mean(),
                 focal=((1-np.exp(-ce))**2*ce).mean(),bce=ce.mean(),**assess(m,y,target==1))
        assert cv2.imwrite(str(path),m.astype('uint8')*255)
    o.write_csv(OUT/'capsule.csv',rows)
    o.load_cases(OUT)

if __name__=='__main__':
    run()
