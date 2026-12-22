"""G6h.3a/H3b/H4: bounded capsule recovery and auditable cortical profiles."""
import numpy as np
from scipy.ndimage import binary_propagation, distance_transform_edt, label

CAP_BASE = 'native04'
CAP_MODELS = (CAP_BASE, 'band_only', 'prob_035', 'prob_030')
CAP_PAIRS = tuple((m, CAP_BASE) for m in CAP_MODELS[1:])
CONNECT = np.ones((3,3), bool)
REGION_FIELDS = ('area_px','area_fraction','mean_gray','p90_gray','std_gray','entropy_bits','glcm_contrast')
RELATIVE = (('cortex_cec','global'),('cortex_medulla','global'),('cortex_medulla','near_05'))
REL_FIELDS = ('ratio_pct','difference_gray','contrast_pct')


def expand_capsule(base, prob):
    """Fixed sensitivity grid. Preserve baseline; only connected bounded additions."""
    base,prob=np.asarray(base),np.asarray(prob)
    if (base.ndim!=2 or base.dtype!=np.bool_ or prob.shape!=base.shape
            or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1))):
        raise ValueError('Invalid capsule probability map')
    radius=max(1,min(16,int(round(.08*np.sqrt(base.sum()/np.pi)))))
    if not base.any():
        return {m:base.copy() for m in CAP_MODELS},radius
    band=(~base)&(distance_transform_edt(~base)<=radius)
    result={CAP_BASE:base.copy(),'band_only':base|band}
    for m,t in (('prob_035',.35),('prob_030',.30)):
        result[m]=binary_propagation(base,structure=CONNECT,mask=base|(band&(prob>=t)))
    return result,radius


def capsule_values(base, candidate, manual, cortex):
    base,candidate,manual,cortex=map(np.asarray,(base,candidate,manual,cortex))
    if (base.ndim!=2 or any(x.shape!=base.shape or x.dtype!=np.bool_ for x in (base,candidate,manual,cortex))
            or np.any(base&~candidate) or np.any(cortex&~manual)):
        raise ValueError('Invalid capsule evaluation')
    def div(x,y): return float(x/y) if y else None
    n,p,c=int(manual.sum()),int(candidate.sum()),int(cortex.sum())
    hit=int((candidate&manual).sum()); add=candidate&~base; an=int(add.sum()); inside=int((add&manual).sum())
    return dict(capsule_dice=div(2*hit,n+p),capsule_iou=div(hit,n+p-hit),capsule_recall=div(hit,n),
        capsule_precision=div(hit,p),cortex_coverage=div(int((candidate&cortex).sum()),c),
        cortex_new_fraction=div(int((add&cortex).sum()),c),added_fraction=div(an,n),
        added_exterior_fraction=div(an-inside,n),added_precision=div(inside,an),
        capsule_px=p,added_px=an,added_inside_px=inside,added_outside_px=an-inside,
        cortex_new_px=int((add&cortex).sum()))


def intrinsic_quality(labels, capsule, sectors):
    """Availability flags, not clinical quality, confidence, or reference overlap."""
    labels,capsule,sectors=map(np.asarray,(labels,capsule,sectors))
    if (labels.ndim!=2 or capsule.shape!=labels.shape or sectors.shape!=labels.shape or capsule.dtype!=np.bool_
            or not np.isin(labels,[0,1,2,3]).all() or not np.isin(sectors,[0,1,2,3]).all()
            or np.any((labels>0)&~capsule)):
        raise ValueError('Invalid intrinsic quality inputs')
    k=int(capsule.sum()); c=labels==1; n=int(c.sum()); comps,nc=label(c,structure=CONNECT)
    sizes=np.bincount(comps.ravel())[1:] if nc else []
    counts=[int((c&(sectors==s)).sum()) for s in (1,2,3)]
    geometry=bool(sectors.any()); valid=sum(v>=32 for v in counts) if geometry else 0
    status='insufficient_cortex' if n<32 else 'unavailable_geometry' if not geometry else 'partial_regions' if valid<3 else 'available_regions'
    return dict(capsule_px=k,cortex_px=n,medulla_px=int((labels==2).sum()),cec_px=int((labels==3).sum()),
        cortex_capsule_fraction=n/k if k else None,unclassified_capsule_fraction=float((capsule&(labels==0)).sum()/k) if k else None,
        cortex_components=int(nc),largest_cortex_component_fraction=float(max(sizes)/n) if n else None,
        sector_1_px=counts[0] if geometry else None,sector_2_px=counts[1] if geometry else None,
        sector_3_px=counts[2] if geometry else None,valid_sectors=int(valid),geometry_available=int(geometry),availability=status)


def overlap_parts(pred, ref, predicted_capsule, manual_capsule, roi):
    """Reference-relative regions. Unknown annotations are not assumed negative."""
    p,y,k,m,r=map(np.asarray,(pred,ref,predicted_capsule,manual_capsule,roi))
    if (p.ndim!=2 or any(x.shape!=p.shape for x in (y,k,m,r)) or any(x.dtype!=np.bool_ for x in (k,m,r))
            or not np.isin(p,[0,1,2,3]).all() or not np.isin(y,[0,1,2,3]).all()
            or np.any((p>0)&~k) or np.any((y>0)&~m)):
        raise ValueError('Invalid regional overlap inputs')
    c=(p==1)&r; target=(y==1)&r; hit=c&target; miss=target&~c; add=c&~target
    return (hit,miss&k,miss&~k,add&m&(y==0),add&np.isin(y,[2,3]),add&~m)


def overlap_values(pred,ref,k,m,roi):
    hit,mi,mo,au,ak,ae=overlap_parts(pred,ref,k,m,roi)
    h,i,o,u,t,e=map(lambda a:int(a.sum()),(hit,mi,mo,au,ak,ae))
    n=h+i+o; p=h+u+t+e
    def div(a,b): return float(a/b) if b else None
    return dict(reference_px=n,predicted_px=p,hit_px=h,missed_inside_px=i,missed_outside_px=o,
        added_unknown_px=u,added_other_tissue_px=t,added_exterior_px=e,
        recall=div(h,n),dice=div(2*h,p+n),precision_known=div(h,h+t+e),
        omitted_inside_fraction=div(i,n),omitted_outside_fraction=div(o,n),added_unknown_fraction=div(u,p))


def profile_key(row):
    return row['filename'],row['exam'],row['model'],int(row['seed'])


def index_unique(rows,key):
    result={}
    for r in rows:
        k=key(r)
        if k in result: raise ValueError('Duplicate profile source row: '+str(k))
        result[k]=r
    return result


def number(value):
    if value is None or value=='': return None
    x=float(value)
    if not np.isfinite(x): raise ValueError('Nonfinite profile value')
    return x


def build_profiles(global_rows,relative_rows,region_rows,quality_rows,fields):
    """Join exact case/model/seed keys; do not average ROIs or impute missing measures."""
    glob=index_unique((r for r in global_rows if int(r['erosion'])==0),profile_key)
    rel=index_unique((r for r in relative_rows if int(r['erosion'])==1 and (r['comparison'],r['method']) in RELATIVE),
        lambda r:(profile_key(r),r['comparison'],r['method']))
    reg=index_unique(region_rows,lambda r:(profile_key(r),int(r['sector'])))
    qc=index_unique(quality_rows,profile_key); keys=set(glob)
    if (not keys or set(qc)!=keys or set(rel)!={(k,c,m) for k in keys for c,m in RELATIVE}
            or set(reg)!={(k,s) for k in keys for s in (1,2,3)}): raise ValueError('Incomplete or unmatched profile sources')
    names=[f'cortex__{f}' for f in fields]+[f'{c}__{m}__{f}' for c,m in RELATIVE for f in REL_FIELDS]+[f'sector_{s}__{f}' for s in (1,2,3) for f in REGION_FIELDS]
    rows=[]
    for k in sorted(keys):
        n,e,model,seed=k; v={f'cortex__{f}':number(glob[k][f]) for f in fields}
        for c,m in RELATIVE:
            v.update({f'{c}__{m}__{f}':number(rel[k,c,m][f]) for f in REL_FIELDS})
        for s in (1,2,3): v.update({f'sector_{s}__{f}':number(reg[k,s][f]) for f in REGION_FIELDS})
        support={}
        for c,m in RELATIVE:
            d=rel[k,c,m]; prefix=f'{c}__{m}'
            support.update({f'{prefix}__status':d['status'],f'{prefix}__matched_weight_px':number(d['matched_weight_px']),
                            f'{prefix}__cortex_matched_fraction':number(d['cortex_matched_fraction']),
                            f'{prefix}__reference_matched_fraction':number(d['reference_matched_fraction']),
                            f'{prefix}__mean_abs_offset_px':number(d['mean_abs_offset_px'])})
        q=qc[k]
        if number(glob[k]['area_px'])!=number(q['cortex_px']): raise ValueError('Profile cortex area mismatch')
        rows.append(dict(filename=n,exam=e,model=model,seed=seed,**v,**support,
            qc_availability=q['availability'],qc_valid_sectors=int(q['valid_sectors']),
            qc_cortex_capsule_fraction=number(q['cortex_capsule_fraction']),
            qc_unclassified_capsule_fraction=number(q['unclassified_capsule_fraction']),
            profile_available_features=sum(x is not None for x in v.values()),profile_total_features=len(names)))
    return rows,tuple(names)
