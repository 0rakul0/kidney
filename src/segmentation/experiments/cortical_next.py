"""Controlled zero-class recovery, bounded row matching and observed 2-D cortical sectors."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from . import h2_relative as h2

BASE = 'G6g_individual'
MARGINS = (('G6h2b_m025', .25), ('G6h2b_m050', .50), ('G6h2b_m100', 1.))
RECOVERY_MODELS = (BASE, *(m for m,_ in MARGINS))
NEAR = (('near_02', .02), ('near_05', .05))
METHODS = (*h2.METHODS, *(m for m,_ in NEAR))


def recover(logits, pred, capsule):
    """Only 0->1 edits, using frozen margin and distance to ORIGINAL cortex."""
    logits,pred,capsule = map(np.asarray,(logits,pred,capsule))
    if (pred.ndim!=2 or logits.shape!=(4,*pred.shape) or capsule.shape!=pred.shape
            or capsule.dtype!=np.bool_ or not np.isfinite(logits).all()
            or not np.isin(pred,[0,1,2,3]).all() or np.any((pred>0)&~capsule)):
        raise ValueError('Invalid frozen logits/labels/capsule')
    # A different floating point tie at softmax is harmless only within tolerance.
    winner=np.take_along_axis(logits,pred.astype(int)[None],axis=0)[0]
    if np.any((logits.max(0)-winner)[capsule]>1e-6):
        raise ValueError('Cached logits do not reproduce frozen mask')
    pool=capsule&(pred==0)
    radius=max(1,min(16,int(round(.08*np.sqrt(capsule.sum()/np.pi)))))
    near=distance_transform_edt(pred!=1)<=radius if (pred==1).any() else np.zeros(pred.shape,bool)
    eligible=pool&near&(logits[1]>=np.maximum(logits[2],logits[3]))
    margin=logits[0]-logits[1]
    out={BASE:pred.copy()}
    for name,t in MARGINS:
        x=pred.copy(); x[eligible&(margin<=t)]=1; out[name]=x
    return out,radius


def additions(base, pred, ref, manual, capsule):
    """Reader-relative known/unknown additions and oracle potential, not a model."""
    base,pred,ref,manual,capsule=map(np.asarray,(base,pred,ref,manual,capsule))
    if (any(x.shape!=base.shape for x in (pred,ref,manual,capsule))
            or manual.dtype!=np.bool_ or capsule.dtype!=np.bool_
            or not np.isin(ref,[0,1,2,3]).all() or np.any((ref>0)&~manual)
            or np.any((base!=pred)&~((base==0)&(pred==1)&capsule))):
        raise ValueError('Invalid selective recovery partition')
    add=(base==0)&(pred==1); known_c=add&(ref==1)
    known_other=add&np.isin(ref,[2,3]); outside=add&~manual
    unknown=add&manual&(ref==0)
    n=int((ref==1).sum()); k=int((known_c|known_other|outside).sum())
    count=int(add.sum()); possible=int(((base==0)&capsule&(ref==1)).sum())
    return dict(reference_px=n,add_px=count,add_cortex_px=int(known_c.sum()),
                add_other_tissue_px=int(known_other.sum()),add_exterior_px=int(outside.sum()),
                add_unknown_px=int(unknown.sum()),candidate_oracle_px=possible,
                precision_known=float(known_c.sum()/k) if k else None,
                unknown_fraction=float(unknown.sum()/count) if count else None,
                recovered_fraction=float(known_c.sum()/n) if n else None,
                oracle_fraction=float(possible/n) if n else None,
                known_wrong_fraction=float((known_other|outside).sum()/n) if n else None)


def row_transport(cy,ry,tolerance):
    """Greedy capacity matching: exact rows first, then increasing displacement.

    Counts below the row minimum are excluded. Tie order is negative then positive
    offset. This deterministic heuristic is not a maximum-flow optimum.
    """
    cy,ry=np.asarray(cy),np.asarray(ry)
    if (cy.ndim!=1 or cy.shape!=ry.shape or len(cy)==0 or tolerance<0
            or np.any(cy<0) or np.any(ry<0)):
        raise ValueError('Invalid row counts')
    c=np.where(cy>=h2.MIN_ROW_PIXELS,cy,0).astype(np.int64)
    r=np.where(ry>=h2.MIN_ROW_PIXELS,ry,0).astype(np.int64)
    cw=np.zeros_like(c); rw=np.zeros_like(r); n=len(c); cost=0; signed=0; maxoff=0
    for d in range(min(tolerance,n-1)+1):
        for shift in ((0,) if d==0 else (-d,d)):
            lo,hi=max(0,-shift),min(n,n-shift)
            a=slice(lo,hi); b=slice(lo+shift,hi+shift)
            w=np.minimum(c[a],r[b]); c[a]-=w; r[b]-=w; cw[a]+=w; rw[b]+=w
            mass=int(w.sum()); cost+=mass*d; signed+=mass*shift
            if mass: maxoff=max(maxoff,d)
    return cw,rw,cost,signed,maxoff


def adaptive(image,labels,reference,capsule,erosion=1):
    base=h2.measure(image,labels,reference,erosion)
    capsule=np.asarray(capsule)
    if capsule.shape!=image.shape or capsule.dtype!=np.bool_: raise ValueError('Invalid geometry')
    c,r=labels==1,labels==reference
    if erosion:
        st=np.ones((3,3),bool); c=binary_erosion(c,structure=st); r=binary_erosion(r,structure=st)
    cy,ry=c.sum(1),r.sum(1); nc,nr=int(cy.sum()),int(ry.sum())
    yy=np.flatnonzero(capsule.any(1)); height=int(yy[-1]-yy[0]+1) if len(yy) else 0
    cs=np.divide((image*c).sum(1,dtype=float),cy,out=np.zeros(len(cy)),where=cy>0)
    rs=np.divide((image*r).sum(1,dtype=float),ry,out=np.zeros(len(ry)),where=ry>0)
    for d in base:
        same=d['method']=='matched_rows'; support=d['matched_weight_px']
        d.update(tolerance_px=0 if same else None,mean_abs_offset_px=0. if same and support else None,
                 signed_offset_px=0. if same and support else None,max_offset_px=0 if same and support else None,
                 cortex_rows=d['matched_rows'] if same else None,reference_rows=d['matched_rows'] if same else None)
    for name,frac in NEAR:
        t=int(np.floor(frac*height)); cw,rw,cost,signed,maxoff=row_transport(cy,ry,t)
        weight=int(cw.sum()); ncr=int((cw>0).sum()); nrr=int((rw>0).sum())
        d=dict(method=name,cortex_px=nc,reference_px=nr,matched_rows=min(ncr,nrr),matched_weight_px=weight,
               cortex_matched_fraction=weight/nc if nc else None,reference_matched_fraction=weight/nr if nr else None,
               cortex_mean_gray=None,reference_mean_gray=None,ratio_pct=None,difference_gray=None,contrast_pct=None,
               status='ok',tolerance_px=t,mean_abs_offset_px=cost/weight if weight else None,
               signed_offset_px=signed/weight if weight else None,max_offset_px=maxoff if weight else None,
               cortex_rows=ncr,reference_rows=nrr)
        if not height: d['status']='no_capsule_geometry'
        elif min(nc,nr)<h2.MIN_PIXELS: d['status']='insufficient_tissue'
        elif min(ncr,nrr)<h2.MIN_ROWS or weight<h2.MIN_PIXELS: d['status']='insufficient_shared_rows'
        else:
            mc=float(cw@cs/weight); mr=float(rw@rs/weight)
            d.update(cortex_mean_gray=mc,reference_mean_gray=mr,difference_gray=mr-mc,
                     contrast_pct=100*(mr-mc)/(mr+mc) if mr+mc>0 else None,
                     ratio_pct=100*mc/mr if mr>=1 else None,status='ok' if mr>=1 else 'reference_mean_below_one')
        base.append(d)
    return base


def sectors(capsule):
    """Shared geometric thirds along the major PCA axis, not anatomical pole labels."""
    capsule=np.asarray(capsule)
    if capsule.ndim!=2 or capsule.dtype!=np.bool_: raise ValueError('Invalid capsule')
    yy,xx=np.where(capsule); out=np.zeros(capsule.shape,np.uint8)
    meta=dict(status='insufficient_geometry',axis_y=None,axis_x=None,extent_px=None,anisotropy=None)
    if len(yy)<32: return out,meta
    pts=np.column_stack((yy,xx)); center=pts.mean(0); eig,vec=np.linalg.eigh(np.cov(pts,rowvar=False))
    if eig[0]<=1e-6: return out,meta
    ratio=float(np.sqrt(eig[1]/eig[0])); meta['anisotropy']=ratio
    if ratio<1.1: return out,meta
    axis=vec[:,1]; axis*=1 if axis[np.argmax(np.abs(axis))]>=0 else -1
    q=(pts-center)@axis; lo,hi=q.min(),q.max()
    if hi-lo<6: return out,meta
    y,x=np.ogrid[:capsule.shape[0],:capsule.shape[1]]
    v=((y-center[0])*axis[0]+(x-center[1])*axis[1]-lo)/(hi-lo)
    out=np.clip(np.floor(v*3),0,2).astype(np.uint8)+1
    meta.update(status='ok',axis_y=float(axis[0]),axis_x=float(axis[1]),extent_px=float(hi-lo))
    return out,meta


def sector_values(image,labels,sector,describe):
    if labels.shape!=image.shape or sector.shape!=image.shape or not np.isin(labels,[0,1,2,3]).all() or not np.isin(sector,[0,1,2,3]).all():
        raise ValueError('Invalid sector input')
    cortex=labels==1; total=int(cortex.sum()); ok=bool(sector.any())
    for i in (1,2,3):
        roi=cortex&(sector==i); d=describe(image,roi)
        if not ok:
            d={k:None for k in d}; d['roi_valid']=False
        d['area_fraction']=float(roi.sum()/total) if ok and total else None
        yield i,d
