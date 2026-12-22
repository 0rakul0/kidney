"""G6h.1: controlled cortical-only residual and partial-label supervision."""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = 'G6g_individual'
ARMS = ('G6h1_legacy', 'G6h1_masked')
MODELS = (BASE, *ARMS)
PAIRS = ((ARMS[0], BASE), (ARMS[1], BASE), (ARMS[1], ARMS[0]))
LIMIT = 2.
GUARD = .005


class CorticalResidual(nn.Module):
    """Same capacity in both arms. No raw intensity or manual mask at inference."""
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(12, 24, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(24, 24, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(24, 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, z, guide, capsule):
        if z.ndim != 4 or z.shape[1] != 4 or guide.shape != (len(z),7,*z.shape[-2:]) or capsule.shape != (len(z),1,*z.shape[-2:]):
            raise ValueError('Expected aligned native logits, seven guides and capsule')
        z = z.detach().float()
        k = capsule.float()
        g = guide.float().clamp(0,1) * k
        x = torch.cat((z.softmax(1)*k, g[:,:4]*g[:,4:5], g[:,4:], k), 1)
        delta = LIMIT * self.head(x).tanh() * k
        out = torch.cat((z[:,:1], z[:,1:2]+delta, z[:,2:]), 1)
        return out, delta


def supervision(labels, manual_capsule, predicted_capsule, mode):
    """Labels 1/2/3 known; zero within reader capsule unknown in masked arm."""
    if mode not in ARMS or labels.shape != manual_capsule.shape or labels.shape != predicted_capsule.shape:
        raise ValueError('Invalid supervision mode or shape')
    if not torch.all((labels>=0)&(labels<=3)) or torch.any((labels>0)&~manual_capsule):
        raise ValueError('Invalid manual tissue labels')
    if manual_capsule.dtype != torch.bool or predicted_capsule.dtype != torch.bool:
        raise ValueError('Expected boolean capsules')
    known = (labels>0) | ~manual_capsule if mode == ARMS[1] else torch.ones_like(manual_capsule)
    return labels==1, predicted_capsule & known


def cortical_loss(z, delta, capsule, readers, mode):
    """Reader-specific BCE + Dice, averaged over available readers; unknown ignored."""
    k = capsule[:,0].bool()
    margin = z[:,1] - torch.logsumexp(z[:,[0,2,3]], dim=1)
    losses = []
    for labels, manual in readers:
        target, valid = supervision(labels,manual,k,mode)
        if not valid.any():
            continue
        logits, y = margin[valid], target[valid].float()
        p = logits.sigmoid()
        losses.append(F.binary_cross_entropy_with_logits(logits,y) + 1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1))
    if not losses:
        return None
    return torch.stack(losses).mean() + .01*delta.abs().sum()/k.sum().clamp_min(1)


def admissible(score, baseline):
    """A1 selection guard: at most 0.5 percentage points loss per other tissue."""
    return all(score[k] >= baseline[k]-GUARD-1e-12 for k in ('medulla_iou','central_echo_complex_iou'))


def exam_stats(values, exams, bootstrap=10000):
    if len(values)!=len(exams): raise ValueError('Unmatched values and exams')
    groups=defaultdict(list)
    for e,v in zip(exams,values): groups[e].append(v)
    x=np.array([np.mean(v) for _,v in sorted(groups.items())],float)
    if not len(x): return None,None,None
    if not np.isfinite(x).all(): raise ValueError('Nonfinite statistic')
    if len(x)==1: return float(x.mean()),None,None
    draw=np.random.default_rng(2026).integers(0,len(x),size=(bootstrap,len(x)))
    lo,hi=np.quantile(x[draw].mean(1),[.025,.975])
    return float(x.mean()),float(lo),float(hi)


def panel(rows, models, seeds, pairs, bootstrap=10000):
    """Matched common-case panel: seeds averaged, then exams equally weighted."""
    groups=defaultdict(dict)
    for r in rows:
        g=groups[r['reference'],r['metric']]
        key=(r['model'],int(r['seed']),r['exam'],r['filename'])
        if key in g: raise ValueError('Duplicate panel row')
        g[key]=r['value']
    summary,contrasts=[],[]
    for (ref,metric),data in sorted(groups.items()):
        cases=sorted({(e,f) for m,s,e,f in data})
        if set(data)!={(m,s,e,f) for m in models for s in seeds for e,f in cases}:
            raise ValueError('Incomplete matched panel')
        v={m:[] for m in models}; exams=[]
        for e,f in cases:
            raw={m:[data[m,s,e,f] for s in seeds] for m in models}
            if any(x is None for a in raw.values() for x in a): continue
            exams.append(e)
            for m,a in raw.items(): v[m].append(float(np.mean(a)))
        common=dict(reference=ref,metric=metric,n_images=len(cases),n_exams=len({e for e,f in cases}),
                    n_valid_images=len(exams),n_valid_exams=len(set(exams)))
        for m in models:
            mean,lo,hi=exam_stats(v[m],exams,bootstrap)
            summary.append(dict(model=m,**common,mean=mean,image_mean=float(np.mean(v[m])) if exams else None,p025=lo,p975=hi))
        for m,c in pairs:
            mean,lo,hi=exam_stats(np.asarray(v[m])-np.asarray(v[c]),exams,bootstrap)
            contrasts.append(dict(model=m,control=c,**common,delta=mean,p025=lo,p975=hi))
    return summary,contrasts


def omission_audit(rows):
    """Audit H1b individual rows; report reader-relative counts/fractions."""
    keys=set(); grouped=defaultdict(list)
    fields=('missed_outside_capsule_px','missed_as_unknown_inside_px','missed_as_medulla_px','missed_as_cec_px')
    added=('added_unknown_inside_reader_px','added_other_tissue_px','added_outside_reader_px')
    for r in rows:
        key=(r['model'],int(r['seed']),r['reader'],r['exam'],r['filename'])
        if key in keys: raise ValueError('Duplicate spatial row')
        keys.add(key)
        if r['model']!=BASE: continue
        n=int(r['reference_px']); miss=int(r['missed_px']); v=[int(r[k]) for k in fields]; a=[int(r[k]) for k in added]
        if min([n,miss,*v,*a])<0 or sum(v)!=miss or sum(v[1:])!=int(r['missed_inside_capsule_px']) or int(r['retained_px'])+miss!=n or sum(a)!=int(r['added_px']):
            raise ValueError('Invalid omission/addition partition')
        grouped[r['reader'],r['exam'],r['filename']].append((int(r['seed']),n,v,a))
    out=[]
    for reader in ('A1','A2'):
        group={k:v for k,v in grouped.items() if k[0]==reader}
        expected=(50,40) if reader=='A1' else (49,39)
        if (len(group),len({k[1] for k in group}))!=expected: raise ValueError('Unexpected H1b cohort')
        exams=[]; fractions=[]; additions=[]
        for (_,e,_),rs in sorted(group.items()):
            if sorted(r[0] for r in rs)!=[42,123,2026] or len({r[1] for r in rs})!=1 or rs[0][1]<=0:
                raise ValueError('Unmatched spatial seeds')
            exams.append(e)
            fractions.append(np.mean([np.array(r[2])/r[1] for r in rs],axis=0))
            additions.append(np.mean([np.array(r[3])/r[1] for r in rs],axis=0))
        for j,name in enumerate((*fields,*added)):
            values=np.asarray(fractions if j<len(fields) else additions)[:,j if j<len(fields) else j-len(fields)]
            mean,lo,hi=exam_stats(values,exams)
            out.append(dict(reader=reader,category=name,n_images=len(group),n_exams=len(set(exams)),fraction_of_reference=mean,p025=lo,p975=hi))
    return out
