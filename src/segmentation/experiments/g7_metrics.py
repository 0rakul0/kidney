"""G7 metrics on native pixels, and frozen exam partition helpers."""
import hashlib
import csv
from collections import Counter
import cv2
import numpy as np

REGIONS=("cortex","medulla","central_echo_complex","mean_foreground")
METRICS=("dice","iou","precision","recall","hd95_px")


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def validate_partition(rows,folds):
    if Counter(r["split"] for r in rows)!={"train":234,"val":50,"test":51}:
        raise ValueError("Expected 234/50/51 original partition")
    names={}
    exams={}
    images={}
    for r in rows:
        name=r["filename"]
        if "/" in name or "\\" in name or not name.lower().endswith(".png") or name in names:
            raise ValueError("Invalid/duplicate filename")
        names[name]=r
        for index,key in ((exams,"exam_id"),(images,"image_sha1")):
            if not r[key] or index.setdefault(r[key],r["split"])!=r["split"]:
                raise ValueError("Cross-split overlap "+key)
    expected={r["filename"]:(r["split"],r["exam_id"]) for r in rows if r["split"]!="test"}
    actual={r["filename"]:(r["split"],r["exam_id"]) for r in folds}
    if len(folds)!=284 or actual!=expected:
        raise ValueError("OOF manifest differs")
    assignments={}
    for r in folds:
        fold=int(r["held_out_fold"])
        if fold not in (0,1,2) or assignments.setdefault(r["exam_id"],fold)!=fold:
            raise ValueError("Invalid OOF exam assignment")
    test=sorted((r for r in rows if r["split"]=="test"),key=lambda r:r["filename"])
    exams=sorted({r["exam_id"] for r in test})
    np.random.default_rng(42).shuffle(exams)
    assignment={name:i%3 for i,name in enumerate(exams)}
    return [dict(filename=r["filename"],exam_id=r["exam_id"],fold=assignment[r["exam_id"]]) for r in test]


def surface(m):
    a=np.asarray(m,np.uint8)
    return a.astype(bool)&~cv2.erode(a,np.ones((3,3),np.uint8),
                                      borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)


def hd95(a,b):
    """Max of the two directional 95th percentiles, in native pixels."""
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    if not a.any() or not b.any():
        return None
    sa,sb=surface(a),surface(b)
    da=cv2.distanceTransform((~sa).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    db=cv2.distanceTransform((~sb).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return float(max(np.percentile(da[sb],95),np.percentile(db[sa],95)))


def overlap(pred,ref):
    """ref can be a hard binary mask or the average of two reader masks."""
    p=np.asarray(pred,bool)
    r=np.asarray(ref,np.float64)
    if p.shape!=r.shape or not np.isfinite(r).all() or np.any((r<0)|(r>1)):
        raise ValueError("Invalid reference")
    tp=float(r[p].sum())
    a,b=int(p.sum()),float(r.sum())
    if b<=0:
        raise ValueError("Reference class absent; do not treat missing annotations as negatives")
    return dict(dice=2*tp/(a+b),iou=tp/(a+b-tp),
                precision=tp/a if a else 0.,recall=tp/b)


def scores(pred,a,b=None):
    result={}
    for c,region in enumerate(REGIONS[:3],1):
        p=pred==c
        aa=a==c
        bb=b==c if b is not None else None
        values=overlap(p,aa if bb is None else (aa.astype(np.float32)+bb)*.5)
        h=hd95(p,aa)
        if bb is not None:
            h2=hd95(p,bb)
            h=(h+h2)/2 if h is not None and h2 is not None else None
        values.update(hd95_px=h)
        for key,value in values.items():
            result[region+"_"+key]=value
    for key in METRICS:
        values=[result[r+"_"+key] for r in REGIONS[:3]]
        result["mean_foreground_"+key]=float(np.mean(values)) if None not in values else None
    return result


def bootstrap(values,exams,n=10000):
    """Exam-cluster percentile interval for image-weighted means."""
    a=np.asarray(values,dtype=float)
    e=np.asarray(exams)
    if not len(a) or len(a)!=len(e) or not np.isfinite(a).all():
        raise ValueError("Invalid bootstrap input")
    groups=np.unique(e)
    sums=np.array([a[e==x].sum() for x in groups])
    counts=np.array([(e==x).sum() for x in groups])
    draw=np.random.default_rng(2026).integers(0,len(groups),size=(n,len(groups)))
    return np.quantile(sums[draw].sum(1)/counts[draw].sum(1),[.025,.975])
