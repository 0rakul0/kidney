import numpy as np
import pytest
from src.reconstruction.posed import compound,world_points
from src.reconstruction.r3 import synthetic,reconstruct,perturb


def test_exact_plane_and_origin():
    y=np.ones((1,3,4),np.uint8); v=np.full(y.shape,.4); p=np.eye(4)[None]; p[0,:3,3]=[10,20,32]
    r,_=compound(v,y,y>0,p,[2,1],(5,3,4),(2,2,1),[10,20,30])
    assert (r.labels[1]==1).all() and (r.label_status[1]==1).all()
    assert np.allclose(r.intensity[1],.4) and (r.frame_count[1]==1).all()
    assert (r.labels[[0,2,3,4]]==255).all()


def test_rotated_plane():
    p=np.eye(4)[None]; p[0,:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]; p[0,2,3]=2
    y=np.ones((1,3,3),np.uint8); v=y*.3
    r,_=compound(v,y,y>0,p,[1,1],(3,3,3),(1,1,1))
    assert (r.labels[:,:,0]==1).all() and (r.labels[:,:,1:]==255).all()


def test_weighted_majority_and_intensity():
    p=np.repeat(np.eye(4)[None],3,0); y=np.array([[[1]],[[1]],[[3]]]); v=np.array([[[.2]],[[.4]],[[.9]]]); valid=np.ones_like(y)
    r,_=compound(v,y,valid,p,[1,1],(1,1,1),(1,1,1))
    assert r.labels.item()==1 and r.intensity.item()==pytest.approx(.3)
    assert r.frame_count.item()==3 and r.agreement.item()==pytest.approx(2/3) and r.source_frame.item()==0
    r,_=compound(v[1:],y[1:],valid[1:],p[1:],[1,1],(1,1,1),(1,1,1))
    assert r.labels.item()==255 and np.isnan(r.intensity.item()) and r.source_frame.item()==-1


def test_unknown_and_distributed_support():
    p=np.eye(4)[None]; p[0,0,3]=.25
    y=np.array([[[1,255,2]]]); v=np.array([[[.5,.9,np.nan]]]); valid=np.array([[[1,1,0]]])
    r,_=compound(v,y,valid,p,[1,1],(1,1,4),(1,1,1))
    assert r.label_status.tolist()==[[[1,2,0,0]]]
    assert r.intensity_status.tolist()==[[[1,2,0,0]]]
    assert r.support.sum()==pytest.approx(1)
    assert np.isnan(r.intensity[0,0,2:]).all()


def test_bad_geometry_rejected():
    p=np.eye(4)[None]; y=np.ones((1,2,2),np.uint8); v=y*.5
    p[0,0,0]=-1
    with pytest.raises(ValueError): compound(v,y,y,p,[1,1],(2,2,2),(1,1,1))
    with pytest.raises(ValueError): compound(v,y,y,np.eye(4)[None],[1,1],(200,200,200),(1,1,1))
    with pytest.raises(ValueError): compound(v+1,y,y,np.eye(4)[None],[1,1],(2,2,2),(1,1,1))


def test_synthetic_reproducibility_and_pose_perturbation():
    data,passes,y,v=synthetic(); altered=perturb(data)
    assert set(passes)=={0,1} and not np.array_equal(data['poses'],altered['poses'])
    assert np.array_equal(data['images'],altered['images'],equal_nan=True)
    r,rows=reconstruct(data,'linear')
    assert r.labels.shape==y.shape and len(rows)==len(passes)
    assert (r.label_status>0).any() and (r.label_status==0).any()
    assert np.isnan(r.intensity[r.intensity_status==0]).all()
