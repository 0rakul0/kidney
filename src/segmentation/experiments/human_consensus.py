"""Native supervision from independent human masks, with a single-reader fallback."""
import hashlib
import numpy as np
import torch
from . import train_oof_resolutions as o


def prepare(cases,out):
    extra={}
    paired={}
    audit=[]
    for i,(r,image,kidney,a,crop) in enumerate(cases):
        b,cap,_=o.labels(r['filename'],2)
        assert a.shape==b.shape==image.shape
        missing=lambda x: [c for c in (1,2,3) if not (x==c).any()]
        assert not missing(a)
        absent=missing(b)
        paired[i]=not absent
        y=b if paired[i] else a
        target=y[crop].copy()
        target[~kidney[crop]]=0
        extra[i]=torch.from_numpy(target)
        diff=(a!=y)&kidney
        audit.append(dict(filename=r['filename'],split=r['split'],exam=r['exam_id'],
            paired=int(paired[i]),missing_2=','.join(map(str,absent)),pixels=int(kidney.sum()),
            disputed=int(diff.sum()),fraction=float(diff.sum()/max(1,kidney.sum())),
            sha256_a=hashlib.sha256(a.tobytes()).hexdigest(),sha256_b=hashlib.sha256(b.tobytes()).hexdigest(),
            **{f'dice_{c}':o.pipe.binary_dice(a==c,b==c) if c not in absent else '' for c in (1,2,3)}))
        if r['split']=='val':
            extra[i]=(b,target)
    o.write_csv(out/'annotations.csv',audit)
    print('paired',[(s,sum(r['paired'] for r in audit if r['split']==s)) for s in ('train','val')],flush=True)
    return extra,paired


def pack(ys,shape,flip,device):
    b=torch.zeros(shape,dtype=torch.uint8)
    for j,y in enumerate(ys):
        h,w=y.shape
        b[j,:h,:w]=y.flip(1) if flip else y
    return b.to(device)


def human_dice(z,a,b,valid,mode):
    if mode=='agreement':
        return o.masked_dice(z,a,valid & (a==b))
    if mode!='soft':
        raise ValueError(mode)
    p=z.float().softmax(1)[:,1:]*valid[:,None]
    ref=torch.stack([((a==c).float()+(b==c).float())*.5 for c in (1,2,3)],1)*valid[:,None]
    dims=(0,2,3)
    return 1-((2*(p*ref).sum(dims)+1e-6)/(p.sum(dims)+ref.sum(dims)+1e-6)).mean()


def score_pair(pred,a,b):
    out={}
    for c,label in enumerate(('cortex','medulla','central_echo_complex'),1):
        m=pred==c
        aa=a==c
        bb=b==c
        hits=((m&aa).sum()+(m&bb).sum())*.5
        total=m.sum()+.5*(aa.sum()+bb.sum())
        out[label+'_dice']=2*hits/total
        out[label+'_iou']=hits/(total-hits)
    for key in ('dice','iou'):
        out['mean_foreground_'+key]=np.mean([out[l+'_'+key] for l in ('cortex','medulla','central_echo_complex')])
    return out
