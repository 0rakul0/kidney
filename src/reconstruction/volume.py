"""R2: reconstruction from parallel, geometrically calibrated 2-D slices."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt

UNKNOWN = 255
UNOBSERVED, ACQUIRED, INTERPOLATED = 0, 1, 2
CLASSES = (0, 1, 2, 3)


@dataclass
class Volume:
    labels: np.ndarray
    intensity: np.ndarray
    label_status: np.ndarray
    intensity_status: np.ndarray
    spacing: tuple


def signed_fields(labels, spacing):
    """Positive inside each class. Distances use in-plane millimetres."""
    limit = float(np.linalg.norm(np.array(labels.shape)*spacing))
    fields = []
    for c in CLASSES:
        mask = labels == c
        if not mask.any():
            fields.append(np.full(labels.shape, -limit))
        elif mask.all():
            fields.append(np.full(labels.shape, limit))
        else:
            fields.append(distance_transform_edt(mask, sampling=spacing)
                          - distance_transform_edt(~mask, sampling=spacing))
    return np.stack(fields)


def reconstruct(labels, intensity, z_mm, shape, spacing, max_gap_mm=6., method='sdf'):
    """Grid axes z,y,x; slice origin (0,0,z_mm), fixed parallel orientation.

    No extrapolation, registration, or arbitrary oblique poses. The intensity
    interpolation requires tissue agreement at both ends of an interval.
    """
    labels, intensity = np.asarray(labels), np.asarray(intensity, np.float32)
    z_mm, spacing = np.asarray(z_mm, float), np.asarray(spacing, float)
    if (len(shape)!=3 or any(int(n)!=n or n<=0 for n in shape)
            or spacing.shape!=(3,) or not np.isfinite(spacing).all() or (spacing<=0).any()
            or not np.isfinite(max_gap_mm) or max_gap_mm<=0 or method not in ('nearest','sdf')):
        raise ValueError('Invalid reconstruction geometry')
    shape = tuple(map(int, shape))
    if (labels.ndim!=3 or labels.shape!=intensity.shape or labels.shape[1:]!=shape[1:]
            or z_mm.shape!=(len(labels),) or len(labels)==0 or not np.isfinite(z_mm).all()
            or not np.isin(labels, CLASSES).all() or np.isinf(intensity).any()):
        raise ValueError('Invalid acquired slices')
    index = np.rint(z_mm/spacing[0]).astype(int)
    if (not np.allclose(index*spacing[0],z_mm,atol=1e-6,rtol=0)
            or (index<0).any() or (index>=shape[0]).any() or (np.diff(index)<=0).any()):
        raise ValueError('Slice locations must be ordered unique grid planes')
    y = np.full(shape,UNKNOWN,np.uint8)
    v = np.full(shape,np.nan,np.float32)
    ls = np.zeros(shape,np.uint8)
    vs = np.zeros(shape,np.uint8)
    for i,z in enumerate(index):
        y[z],v[z],ls[z]=labels[i],intensity[i],ACQUIRED
        vs[z]=np.where(np.isfinite(intensity[i]),ACQUIRED,UNOBSERVED)
    fields = [signed_fields(a,spacing[1:]) for a in labels] if method=='sdf' else None
    for i,(left,right) in enumerate(zip(index[:-1],index[1:])):
        if (right-left)*spacing[0]>max_gap_mm+1e-6:
            continue
        for z in range(left+1,right):
            a=(z-left)/(right-left)
            if method=='nearest':
                y[z]=labels[i if a<=.5 else i+1]
            else:
                y[z]=((1-a)*fields[i]+a*fields[i+1]).argmax(0)
            ls[z]=INTERPOLATED
            same=(labels[i]==y[z])&(labels[i+1]==y[z])
            known=same & np.isfinite(intensity[i]) & np.isfinite(intensity[i+1])
            v[z,known]=(1-a)*intensity[i,known]+a*intensity[i+1,known]
            vs[z,known]=INTERPOLATED
    return Volume(y,v,ls,vs,tuple(spacing))


def phantom(shape=(64,72,72), spacing=(1.5,1.,1.), seed=42):
    """Synthetic geometry and B-mode-like brightness, not an acoustic simulation."""
    zz,yy,xx=np.indices(shape,dtype=np.float32)
    z=(zz-(shape[0]-1)/2)/(shape[0]*.43)
    y=(yy-(shape[1]-1)/2)/(shape[1]*.33)
    x=(xx-(shape[2]-1)/2)/(shape[2]*.37)
    # Medial indentation varies along the long axis; not a patient anatomy.
    x=x+.32*np.exp(-z*z/.24)*np.maximum(x,0)**2
    r=x*x+y*y+z*z
    labels=np.zeros(shape,np.uint8)
    labels[r<=1]=1
    labels[r<=.68]=2
    cec=((x-.14)/.43)**2+(y/.43)**2+(z/.65)**2<=1
    labels[cec & (labels>0)]=3
    rng=np.random.default_rng(seed)
    brightness=np.array([.07,.34,.20,.74],np.float32)[labels]
    focus=np.exp(-((x+.72)**2/.075+(y-.18)**2/.09+(z-.36)**2/.07))
    brightness+=.40*focus*(labels==1)
    brightness*=rng.lognormal(0,.13,size=shape).astype(np.float32)
    return labels,np.clip(brightness,0,1).astype(np.float32)


def metrics(volume, truth, intensity):
    """Conditional overlap plus true tissue coverage; unknown is not background."""
    truth, intensity=np.asarray(truth),np.asarray(intensity)
    if truth.shape!=volume.labels.shape or intensity.shape!=truth.shape:
        raise ValueError('Reference shape mismatch')
    result={}
    for name,c in (('cortex',1),('medulla',2),('cec',3)):
        gt=truth==c
        result[name]={}
        for scope,status in (('observed',ACQUIRED),('interpolated',INTERPOLATED),('known',None)):
            known=volume.label_status>0 if status is None else volume.label_status==status
            a=gt & known; b=(volume.labels==c)&known
            hits=int((a&b).sum()); union=int((a|b).sum()); total=int(a.sum()+b.sum())
            intensity_known=known & gt & b & (volume.intensity_status>0) & np.isfinite(intensity)
            result[name][scope]=dict(dice=2*hits/total if total else None,
                iou=hits/union if union else None,coverage=float(a.sum()/gt.sum()) if gt.any() else None,
                intensity_coverage=float(intensity_known.sum()/gt.sum()) if gt.any() else None,
                mae=float(np.abs(volume.intensity[intensity_known]-intensity[intensity_known]).mean()) if intensity_known.any() else None)
    return result
