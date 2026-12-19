"""G5: refine a cross-fitted Multi-Atlas using image-derived internal cues.

No target labels. A bright/deep CEC candidate, internal gradients and an
optional geometric concavity cue are proxies, not identified clinical landmarks.
The capsule is fixed; accepted displacements are bounded and nonfolding locally.
"""
import cv2
import numpy as np


def distance(mask):
    return cv2.distanceTransform(np.pad(mask.astype(np.uint8),1),
                                 cv2.DIST_L2,5)[1:-1,1:-1]


def cues(image, capsule):
    k=np.asarray(capsule,bool)
    if image.shape!=k.shape:
        raise ValueError("Image/capsule shape mismatch")
    depth=distance(k)
    zero=np.zeros(k.shape,np.float32)
    if k.sum()<32:
        return zero,zero,depth,0.
    lo,hi=np.percentile(image[k],[5,95])
    if hi-lo<8:
        return zero,zero,depth,0.
    smooth=lambda x,s:cv2.GaussianBlur(x.astype(np.float32),(0,0),s)
    intensity=np.clip((image.astype(np.float32)-lo)/(hi-lo),0,1)*k
    texture=smooth(intensity,2)/np.maximum(smooth(k,2),1e-5)
    d=depth/max(float(depth.max()),1.)
    # The deepest bright signal is a candidate CEC, not a diagnosis or label.
    bright=np.clip((texture-.50)/.40,0,1)*np.clip(d/.35,0,1)*k
    gy,gx=np.gradient(texture)
    edge=np.hypot(gx,gy)*np.clip((d-.08)/.22,0,1)*k
    edge=np.clip(edge/max(float(np.percentile(edge[k],90)),1e-5),0,1)
    # Convex-hull deficit is only a possible hilar-side cue; do not force one.
    y,x=np.where(k)
    hull=cv2.convexHull(np.column_stack((x,y)).astype(np.int32))
    filled=np.zeros(k.shape,np.uint8)
    cv2.fillConvexPoly(filled,hull,1)
    deficit=(filled>0)&~k
    fraction=float(deficit.sum()/max(1,k.sum()))
    if .015<=fraction<=.18:
        yy,xx=np.where(deficit)
        # Weight proximity to the apparent notch softly; retain image evidence.
        radius=max(1.,np.sqrt(k.sum()/np.pi))
        ry,rx=np.ogrid[:k.shape[0],:k.shape[1]]
        proximity=np.exp(-((ry-yy.mean())**2+(rx-xx.mean())**2)/(2*radius**2))
        bright*=.85+.15*proximity.astype(np.float32)
    reliability=float(np.clip((hi-lo)/50,0,1)*np.clip(bright[k].std()/.12,0,1))
    return bright.astype(np.float32),edge.astype(np.float32),depth,reliability


def center(a):
    mass=float(a.sum())
    if mass<=1e-6:
        return None
    yy,xx=np.ogrid[:a.shape[0],:a.shape[1]]
    return np.array([(a*xx).sum()/mass,(a*yy).sum()/mass],np.float32)


def objective(joint,bright,edge):
    c=joint[2]
    e=joint[3]
    cec=2*float((c*bright).sum())/max(float((c*c).sum()+(bright*bright).sum()),1e-6)
    interface=float((e*edge).sum()/max(float(e.sum()),1e-6))
    return .8*cec+.2*interface


def candidate(joint,mask,depth,offset,limit):
    # Smoothly anchor the outer boundary. Native grid, no resampling of ultrasound.
    taper=np.clip((depth-1)/max(2.,2*limit),0,1)
    taper=taper*taper*(3-2*taper)
    dx,dy=(taper*float(offset[0])).astype(np.float32),(taper*float(offset[1])).astype(np.float32)
    dx_y,dx_x=np.gradient(dx)
    dy_y,dy_x=np.gradient(dy)
    jac=(1-dx_x)*(1-dy_y)-dx_y*dy_x
    if jac.min()<=.25:
        return None
    yy,xx=np.mgrid[:mask.shape[0],:mask.shape[1]].astype(np.float32)
    result=np.stack([cv2.remap(np.ascontiguousarray(a),xx-dx,yy-dy,cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,borderValue=0) for a in joint])*mask
    # Do not improve the objective by deleting tissue/support or expanding it excessively.
    before=joint[:3].sum((1,2))
    after=result[:3].sum((1,2))
    if np.any(after<.85*before) or np.any(after>1.15*before):
        return None
    return result


def refine(image,capsule,guide):
    k=np.asarray(capsule,bool)
    g=np.asarray(guide,dtype=np.float32)
    if g.shape!=(7,*k.shape) or not np.isfinite(g).all():
        raise ValueError("Invalid seven-plane atlas")
    bright,edge,depth,reliability=cues(image,k)
    joint=g[:4]*g[4:5]*k
    before=objective(joint,bright,edge)
    info=dict(accepted=0,score_before=before,score_after=before,dx=0.,dy=0.,
              reliability=reliability,limit_px=0.)
    if min(k.shape)<3 or reliability<.15 or center(joint[2]) is None or center(bright) is None:
        return g.copy(),info
    limit=float(np.clip(.20*depth.max(),2,10))
    info["limit_px"]=limit
    shift=center(bright)-center(joint[2])
    shift*=min(1.,limit/max(float(np.linalg.norm(shift)),1e-6))
    offsets=[shift,shift*.5]
    for theta in np.arange(8)*np.pi/4:
        direction=np.array([np.cos(theta),np.sin(theta)],np.float32)
        offsets.extend([direction*limit*.5,direction*limit])
    best,best_score,best_offset=joint,before,np.zeros(2)
    for offset in offsets:
        moved=candidate(joint,k,depth,offset,limit)
        if moved is None:
            continue
        score=objective(moved,bright,edge)-.005*float(np.linalg.norm(offset))/limit
        if score>best_score:
            best,best_score,best_offset=moved,score,offset
    if best_score<before+.005:
        return g.copy(),info
    mass=best[:3].sum(0)
    result=g.copy()
    result[:4]=np.divide(best,mass[None],out=np.zeros_like(best),where=mass[None]>1e-6).clip(0,1)
    result[4]=mass.clip(0,1)
    info.update(accepted=1,score_after=objective(best,bright,edge),
                dx=float(best_offset[0]),dy=float(best_offset[1]))
    return result,info
