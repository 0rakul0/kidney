import numpy as np
import pytest
from src.reconstruction.volume import reconstruct,phantom,metrics,UNKNOWN


def test_acquired_planes_exact_and_no_extrapolation():
    y,v=phantom(shape=(15,30,30)); idx=[2,5,11]
    for method in ('nearest','sdf'):
        r=reconstruct(y[idx],v[idx],np.array(idx)*1.5,y.shape,(1.5,1,1),6,method)
        assert np.array_equal(r.labels[idx],y[idx]) and np.array_equal(r.intensity[idx],v[idx])
        assert (r.label_status[idx]==1).all() and (r.intensity_status[idx]==1).all()
        assert (r.labels[[0,1,6,7,8,9,10,12,13,14]]==UNKNOWN).all()
        assert np.isnan(r.intensity[r.intensity_status==0]).all()
        assert (r.label_status[3:5]==2).all()


def test_no_cross_tissue_interpolation():
    y=np.ones((2,4,4),np.uint8); y[1,1,1]=2
    v=np.ones_like(y,dtype=np.float32); v[0,0,0]=np.nan
    r=reconstruct(y,v,[0,2],(3,4,4),(1,1,1),3)
    assert r.intensity_status[1,1,1]==0 and np.isnan(r.intensity[1,1,1])
    assert r.intensity_status[1,0,0]==0 and r.intensity_status[1,2,2]==2


def test_invalid_geometry_rejected():
    y=np.zeros((2,4,4),np.uint8); v=y.astype(float)
    for z in ([1,1],[2,1],[0,1.1],[-1,2],[0,4]):
        with pytest.raises(ValueError):
            reconstruct(y,v,z,(3,4,4),(1,1,1))
    with pytest.raises(ValueError):
        reconstruct(y+255,v,[0,2],(3,4,4),(1,1,1))


def test_metrics_separate_accuracy_and_coverage():
    y,v=phantom(shape=(15,30,30)); idx=[2,5,11]
    r=reconstruct(y[idx],v[idx],np.array(idx)*1.5,y.shape,(1.5,1,1),6)
    m=metrics(r,y,v)['cortex']
    assert m['observed']['dice']==1 and m['observed']['mae']==0
    assert 0<m['known']['coverage']<1
    assert m['known']['intensity_coverage']<=m['known']['coverage']


def test_single_slice_has_no_interpolation():
    y=np.ones((1,5,5),np.uint8); v=y.astype(float)
    r=reconstruct(y,v,[2],(5,5,5),(1,1,1))
    assert (r.label_status==2).sum()==0 and (r.labels[2]==1).all()
