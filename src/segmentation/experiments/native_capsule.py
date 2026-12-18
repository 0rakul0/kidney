"""Native-grid capsule fine-tuning using the original exam folds."""
import json, shutil, time
from pathlib import Path
import cv2
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from . import distill_native_inner as d
from . import train_oof_resolutions as o

SRC=Path('results/cortex_full_oof')
OUT=Path('results/native_capsule_01')

class Capsule(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Conv2d(1,3,4,4,bias=False)
        nn.init.constant_(self.stem.weight,1/16)
        self.unet=o.pipe.UNet(3,1,16)

    def forward(self,x):
        h,w=x.shape[-2:]
        x=F.pad(x,(0,-w%64,0,-h%64))
        y=self.unet(self.stem(x))
        return F.interpolate(y.float(),scale_factor=4,mode='bilinear',align_corners=False)[...,:h,:w]

def assess(m,y,c):
    n=(m&y).sum()
    return dict(dice=2*n/(m.sum()+y.sum()),iou=n/(m|y).sum(),recall=n/y.sum(),
                precision=n/max(1,m.sum()),missed_cortex=(~m&c).sum()/max(1,c.sum()),
                pixels=m.sum())

def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cases,_,_=d.read_native(SRC)
    OUT.mkdir(exist_ok=False)
    shutil.copy(SRC/'folds.csv',OUT)
    protocol=dict(resolution='native',epochs=12,lr=.00035,seed=42,threshold=.40,tta='horizontal',
                  sha256={p.name:d.digest(p) for p in [SRC/'folds.csv',d.DEFAULT_STUDENT,o.ROOT/'manifest.csv',Path(__file__),*SRC.glob('fold_?.pth')]})
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for split in ('train','val'):
        (OUT/split).mkdir()
    data=[]
    for r,img,_,_,_crop in cases:
        a=cv2.createCLAHE(2.,(8,8)).apply(img)
        b=o.labels(r['filename'])[1]
        data.append(torch.from_numpy(np.stack([a,b])).to('cuda'))
    report=[]
    for k in range(3):
        o.set_seed(42+k)
        train=[i for i,(r,*_) in enumerate(cases) if r['split']=='train' and int(r['held_out_fold'])!=k]
        held=[i for i,(r,*_) in enumerate(cases) if int(r['held_out_fold'])==k]
        assert not {cases[i][0]['exam_id'] for i in train}&{cases[i][0]['exam_id'] for i in held}
        groups={}
        for i in train:
            groups.setdefault(data[i].shape,[]).append(i)
        net=Capsule()
        net.unet.load_state_dict(torch.load(SRC/f'fold_{k}.pth',map_location='cpu',weights_only=True))
        net.to('cuda',memory_format=torch.channels_last)
        opt=torch.optim.AdamW(net.parameters(),lr=protocol['lr'])
        scaler=torch.amp.GradScaler('cuda')
        hist=[]
        for epoch in range(12):
            net.train()
            start=time.perf_counter()
            totals=[]
            batches=[]
            for ids in groups.values():
                ids=np.random.permutation(ids)
                batches.extend(ids[j:j+6] for j in range(0,len(ids),6))
            np.random.shuffle(batches)
            for ids in batches:
                xy=torch.stack([data[i] for i in ids])
                if np.random.rand()<.5:
                    xy=xy.flip(3)
                x,y=xy[:,:1].float()/255,xy[:,1:].float()
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda'):
                    z=net(x)
                p=z.sigmoid()
                dice=1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
                ce=F.binary_cross_entropy_with_logits(z,y,reduction='none')
                loss=dice+ce.mean()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                totals.append(torch.stack([loss,dice,ce.mean(),((1-(-ce).exp())**2*ce).mean()]).detach()*len(ids))
            values=torch.stack(totals).sum(0).cpu().numpy()/len(train)
            assert np.isfinite(values).all()
            hist.append(dict(fold=k,epoch=epoch+1,seconds=time.perf_counter()-start,**dict(zip(['loss','dice_loss','bce','focal'],values))))
            o.write_csv(OUT/f'fold_{k}_history.csv',hist)
            print(hist[-1],flush=True)
        torch.save(net.state_dict(),OUT/f'fold_{k}.pth')
        net.eval()
        with torch.inference_mode():
            for i in held:
                r,img,old,target,_=cases[i]
                x=data[i][None,:1].float()/255
                y=data[i][1].cpu().numpy()>0
                start=time.perf_counter()
                p=(net(x).sigmoid()+net(x.flip(3)).sigmoid().flip(3))[0,0].cpu().numpy()/2
                m=o.pipe.keep_largest_component(p>=protocol['threshold'])>0
                ms=1000*(time.perf_counter()-start)
                assert m.shape==img.shape and cv2.imwrite(str(OUT/r['split']/r['filename']),m.astype('uint8')*255)
                ce=-(y*np.log(p.clip(1e-7))+(~y)*np.log((1-p).clip(1e-7)))
                sdf=o.distances(y.astype('uint8'))[0]
                report.append(dict(filename=r['filename'],split=r['split'],fold=k,ms=ms,
                   dice_loss=1-2*(p*y).sum()/(p.sum()+y.sum()),boundary=(sdf*p).mean(),
                   focal=((1-np.exp(-ce))**2*ce).mean(),bce=ce.mean(),
                   **{'old_'+a:b for a,b in assess(old,y,target==1).items()},**assess(m,y,target==1)))
        o.write_csv(OUT/'capsule.csv',report)
        for split in ['train','val']:
            print(split,{key:np.mean([r[key] for r in report if r['split']==split]).item() for key in ['old_iou','iou','old_missed_cortex','missed_cortex']},flush=True)
    o.load_cases(OUT)

if __name__=='__main__':
    run()
