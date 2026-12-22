"""R3: conservative compounding of calibrated 2-D frames on a world grid."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from .volume import Volume, UNKNOWN

MAX_VOXELS = 2_000_000


@dataclass
class PosedVolume(Volume):
    origin_xyz: tuple
    support: np.ndarray
    agreement: np.ndarray
    frame_count: np.ndarray
    source_frame: np.ndarray
    intensity_weight: np.ndarray


def geometry(shape, spacing, origin):
    s, sp, org = np.asarray(shape), np.asarray(spacing, float), np.asarray(origin, float)
    if (s.shape != (3,) or not np.isfinite(s).all() or (s <= 0).any()
            or not np.equal(s, np.floor(s)).all() or np.prod(s.astype(float)) > MAX_VOXELS
            or sp.shape != (3,) or not np.isfinite(sp).all() or (sp <= 0).any()
            or org.shape != (3,) or not np.isfinite(org).all()):
        raise ValueError('Invalid or oversized world grid (max 2 million voxels)')
    return tuple(map(int,s)), sp, org


def validate(images, labels, valid, poses, pixel_spacing):
    images, labels, valid = np.asarray(images, np.float32), np.asarray(labels), np.asarray(valid)
    poses, ps = np.asarray(poses,float), np.asarray(pixel_spacing,float)
    if (images.ndim != 3 or not all(images.shape) or images.shape != labels.shape
            or images.shape != valid.shape or not np.isin(labels,[0,1,2,3,UNKNOWN]).all()
            or not np.isin(valid,[0,1]).all() or np.isinf(images).any()
            or ((images[np.isfinite(images)] < 0) | (images[np.isfinite(images)] > 1)).any()):
        raise ValueError('Expected N,H,W intensity in [0,1] or NaN, labels 0..3/255, binary validity')
    n=len(images)
    if ps.shape==(2,):
        ps=np.broadcast_to(ps,(n,2))
    if (ps.shape!=(n,2) or not np.isfinite(ps).all() or (ps<=0).any()
            or poses.shape!=(n,4,4) or not np.isfinite(poses).all()):
        raise ValueError('Invalid pixel spacing or frame poses')
    rot=poses[:,:3,:3]
    if (not np.allclose(poses[:,3,:],[0,0,0,1],atol=1e-6,rtol=0)
            or not np.allclose(rot.transpose(0,2,1)@rot,np.eye(3),atol=1e-5,rtol=0)
            or not np.allclose(np.linalg.det(rot),1,atol=1e-5,rtol=0)):
        raise ValueError('Poses must be proper rigid transforms in millimetres')
    return images,labels,valid.astype(bool),poses,ps


def world_points(rows, cols, pose, ps):
    local=np.stack((cols*ps[1],rows*ps[0],np.zeros_like(rows)),axis=-1)
    return local@pose[:3,:3].T+pose[:3,3]


def compound(images, labels, valid, poses, pixel_spacing, shape, spacing, origin=(0,0,0),
             method='linear', min_support=.05):
    """Forward nearest/trilinear splat, no gap filling. Axes z,y,x; pose uses XYZ.

    Status 1 means a winning-class sample has its nearest bin at the voxel;
    status 2 means only distributed support. Neither is an exact voxel-center measurement.
    Labels require a strict weighted majority. Class-conditional intensity excludes
    other labels and nonfinite inputs. source_frame is the largest label contributor.
    """
    shape,sp,org=geometry(shape,spacing,origin)
    images,labels,valid,poses,ps=validate(images,labels,valid,poses,pixel_spacing)
    if method not in ('nearest','linear') or not np.isfinite(min_support) or min_support<=0:
        raise ValueError('Invalid compounding parameters')
    n=int(np.prod(shape)); size=4*n
    votes=np.zeros(size,np.float32); sums=np.zeros_like(votes); iw=np.zeros_like(votes)
    best=np.zeros_like(votes); source=np.full(size,-1,np.int32)
    direct=np.zeros(size,bool); direct_i=np.zeros(size,bool); count=np.zeros(n,np.int32)
    records=[]
    for i,(im,lab,ok,pose,pix) in enumerate(zip(images,labels,valid,poses,ps)):
        rr,cc=np.where(ok & (lab!=UNKNOWN)); c=lab[rr,cc].astype(np.int64); v=im[rr,cc]
        g=((world_points(rr,cc,pose,pix)-org)/sp[::-1])[:,::-1]
        inside=((g>=-.5)&(g<np.asarray(shape)-.5)).all(1)
        g,c,v=g[inside],c[inside],v[inside]
        nearest=np.floor(g+.5).astype(np.int64)
        low=np.floor(g).astype(np.int64); frac=g-low
        keys=[]; weights=[]; values=[]; dirs=[]
        for offset in ([(0,0,0)] if method=='nearest' else product((0,1),repeat=3)):
            if method=='nearest':
                xyz=nearest; w=np.ones(len(g))
            else:
                xyz=low+offset; w=np.prod(np.where(np.asarray(offset),frac,1-frac),axis=1)
            keep=(w>1e-8)&((xyz>=0)&(xyz<np.asarray(shape))).all(1)
            idx=np.ravel_multi_index(xyz[keep].T,shape)
            keys.append(c[keep]*n+idx); weights.append(w[keep]); values.append(v[keep])
            dirs.append((xyz[keep]==nearest[keep]).all(1))
        key=np.concatenate(keys); w=np.concatenate(weights); val=np.concatenate(values); dr=np.concatenate(dirs)
        if len(key):
            u,inv=np.unique(key,return_inverse=True); finite=np.isfinite(val)
            total=np.bincount(inv,weights=w,minlength=len(u))
            votes[u]+=total; sums[u]+=np.bincount(inv,weights=w*np.where(finite,val,0),minlength=len(u))
            iw[u]+=np.bincount(inv,weights=w*finite,minlength=len(u))
            direct[key[dr]]=True; direct_i[key[dr&finite]]=True
            take=total>best[u]; best[u[take]]=total[take]; source[u[take]]=i
            vox=np.unique(u%n); count[vox]+=1
            touched=len(vox)
        else:
            touched=0
        records.append(dict(frame=i,valid_pixels=int(ok.sum()),labeled_pixels=len(rr),in_grid_pixels=len(g),
                            touched_voxels=touched))
    votes=votes.reshape(4,n); winner=votes.argmax(0); flat=np.arange(n); key=winner*n+flat
    support=votes.sum(0); win=votes[winner,flat]
    agreement=np.divide(win,support,out=np.full(n,np.nan,np.float32),where=support>0)
    known=(support>=min_support)&(agreement>.500001)
    ik=known & (iw[key]>=min_support)
    y=np.where(known,winner,UNKNOWN).astype(np.uint8)
    ls=np.where(known,np.where(direct[key],1,2),0).astype(np.uint8)
    vs=np.where(ik,np.where(direct_i[key],1,2),0).astype(np.uint8)
    brightness=np.full(n,np.nan,np.float32)
    brightness[ik]=np.clip(sums[key[ik]]/iw[key[ik]],0,1)
    def grid(a): return a.reshape(shape)
    result=PosedVolume(grid(y),grid(brightness),grid(ls),grid(vs),tuple(sp),tuple(org),
        grid(support),grid(agreement),grid(count),grid(np.where(known,source[key],-1)),grid(np.where(ik,iw[key],0)))
    return result,records
