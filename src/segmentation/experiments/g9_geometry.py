"""G9 diagnostic geometry: no manual annotations are used to expand a query."""
import cv2
import numpy as np

MARGINS=(0,2,5,10,15)

def expanded_support(mask,percent):
    k=np.asarray(mask,dtype=bool)
    if k.ndim!=2 or percent not in MARGINS:
        raise ValueError("Invalid capsule or prespecified margin")
    if not k.any() or percent==0:
        return k.copy(),0
    yy,xx=np.where(k)
    # Radius as a fraction of the shorter axis of the native bounding box.
    radius=max(1,int(np.ceil(min(yy.max()-yy.min()+1,xx.max()-xx.min()+1)*percent/100)))
    distance=cv2.distanceTransform((~k).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return k|(distance<=radius),radius

def overlap_counts(pred,truth,valid=None):
    p,t=np.asarray(pred,bool),np.asarray(truth,bool)
    if p.shape!=t.shape:
        raise ValueError("Geometry mismatch")
    if valid is not None:
        v=np.asarray(valid,bool)
        if v.shape!=p.shape:
            raise ValueError("Invalid validity mask")
        p,t=p&v,t&v
    tp=int((p&t).sum()); fp=int((p&~t).sum()); fn=int((~p&t).sum())
    return dict(tp=tp,fp=fp,fn=fn,pred_pixels=tp+fp,ref_pixels=tp+fn,
        dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
        iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
        precision=tp/(tp+fp) if tp+fp else (1. if not fn else 0.),
        recall=tp/(tp+fn) if tp+fn else 1.)

def complement(k,medulla,cec):
    k,m,s=[np.asarray(x,bool) for x in (k,medulla,cec)]
    if not(k.shape==m.shape==s.shape):
        raise ValueError("Geometry mismatch")
    # Explicit priority CEC > medulla > residual cortex, no anatomical guarantee.
    y=np.zeros(k.shape,np.uint8)
    y[k]=1
    y[k&m]=2
    y[k&s]=3
    return y

def independent_complement(k,aux,threshold=.5):
    """Binary auxiliary head scores are uncalibrated; fixed diagnostic threshold."""
    k=np.asarray(k,bool)
    p=np.asarray(aux)
    if p.shape!=(4,*k.shape) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Expected four finite sigmoid score planes")
    return complement(k,p[1]>=threshold,p[2]>=threshold)

def conservative_cortex(k,direct,indirect,aux,threshold=.5):
    """Selective diagnostic, not a complete segmentation. Unknown stays unknown."""
    p=np.asarray(aux)
    if p.shape!=(4,*k.shape):
        raise ValueError("Score geometry mismatch")
    # The direct multiclass label and auxiliary cortex head must support cortex.
    # Indirect evidence alone is not proof of cortex.
    return np.asarray(k,bool)&(direct==1)&(indirect==1)&(p[0]>=threshold)

def capsule_audit(k,support,y,cap):
    k,support,cap=[np.asarray(v,bool) for v in (k,support,cap)]
    if not(k.shape==support.shape==y.shape==cap.shape) or np.any(k&~support):
        raise ValueError("Invalid support")
    added=support&~k
    result=dict(support_pixels=int(support.sum()),initial_pixels=int(k.sum()),
        added_pixels=int(added.sum()),added_outside_manual=int((added&~cap).sum()),
        added_inside_manual=int((added&cap).sum()),outside_manual_pixels=int((support&~cap).sum()),
        manual_pixels=int(cap.sum()),capsule_iou=overlap_counts(support,cap)["iou"])
    for c in (1,2,3):
        t=y==c
        result[f"class_{c}_pixels"]=int(t.sum())
        result[f"class_{c}_covered"]=int((t&support).sum())
        result[f"class_{c}_recovered"]=int((t&added).sum())
        result[f"class_{c}_recall_ceiling"]=float((t&support).sum()/t.sum()) if t.any() else None
    return result
