"""H2a: original grayscale, global and shared-image-row relative intensity."""
import numpy as np
from scipy.ndimage import binary_erosion

MIN_PIXELS = 32
MIN_ROW_PIXELS = 3
MIN_ROWS = 8
METRICS = ('ratio_pct','difference_gray','contrast_pct')
COMPARISONS = (('cortex_cec',3),('cortex_medulla',2))
METHODS = ('global','matched_rows')


def measure(image, labels, reference, erosion=1):
    """Match row weights, not physical acoustic depth; no brightness-based ROI selection."""
    image,labels=np.asarray(image),np.asarray(labels)
    if (image.ndim!=2 or image.dtype!=np.uint8 or image.shape!=labels.shape
            or not np.isin(labels,[0,1,2,3]).all() or reference not in (2,3) or erosion not in (0,1)):
        raise ValueError('Expected aligned native grayscale and anatomical labels')
    c,r=labels==1,labels==reference
    if erosion:
        st=np.ones((3,3),bool)
        c=binary_erosion(c,structure=st,border_value=0); r=binary_erosion(r,structure=st,border_value=0)
    nc,nr=int(c.sum()),int(r.sum()); cy,ry=c.sum(1),r.sum(1)
    ok=(cy>=MIN_ROW_PIXELS)&(ry>=MIN_ROW_PIXELS)
    w=np.minimum(cy[ok],ry[ok]); support=int(w.sum()); nrows=int(ok.sum())
    common=dict(cortex_px=nc,reference_px=nr,matched_rows=nrows,matched_weight_px=support,
                cortex_matched_fraction=support/nc if nc else None,reference_matched_fraction=support/nr if nr else None)
    def result(method, mc, mr, reason):
        d=dict(method=method,**common,cortex_mean_gray=mc,reference_mean_gray=mr,
               ratio_pct=None,difference_gray=None,contrast_pct=None,status=reason)
        if mc is not None and mr is not None:
            d['difference_gray']=mr-mc
            if mc+mr>0: d['contrast_pct']=100*(mr-mc)/(mc+mr)
            if mr>=1: d['ratio_pct']=100*mc/mr
            else: d['status']='reference_mean_below_one'
        return d
    if min(nc,nr)<MIN_PIXELS:
        return [result(m,None,None,'insufficient_tissue') for m in METHODS]
    global_row=result('global',float(image[c].mean()),float(image[r].mean()),'ok')
    if nrows<MIN_ROWS or support<MIN_PIXELS:
        return [global_row,result('matched_rows',None,None,'insufficient_shared_rows')]
    cs=(image*c).sum(1,dtype=np.float64)[ok]/cy[ok]
    rs=(image*r).sum(1,dtype=np.float64)[ok]/ry[ok]
    local=result('matched_rows',float(np.average(cs,weights=w)),float(np.average(rs,weights=w)),'ok')
    return [global_row,local]


def error(pred,ref):
    return {k:pred[k]-ref[k] if pred[k] is not None and ref[k] is not None else None for k in METRICS}
