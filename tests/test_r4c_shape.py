import numpy as np
import pytest
from src.reconstruction import r4c_shape as r


def phantoms():
    z,y,x=np.indices((33,33,33)); out=[]
    for a,b,c in [(7,9,13),(8,10,12),(6,8,14),(9,9,12)]:
        out.append(((z-16)/a)**2+((y-16)/b)**2+((x-16)/c)**2<=1)
    return out


def test_prior_and_slice_constraint():
    masks=phantoms(); mean,modes,eig=r.fit_shapes(masks,['a','a','b','c'])
    assert mean.shape==(17,17,17) and len(modes)<=r.MAX_MODES
    assert np.allclose(mean,mean[::-1]) and np.allclose(modes,modes[:,::-1])
    for shift in r.SHIFTS:
        observed=masks[1][16+shift]
        for basis in (modes,modes[:0]):
            vol,coef=r.predict(observed,mean,basis)
            assert vol.shape==masks[2].shape and np.array_equal(vol[16],observed)
            assert (abs(coef)<=2.5+1e-6).all() and np.array_equal(vol,vol[::-1])


def test_patient_weighting():
    m=phantoms(); a,_,_=r.fit_shapes(m[:3],['a','b','c'])
    b,_,_=r.fit_shapes([m[0],m[0],m[1],m[2]],['a','a','b','c'])
    assert np.allclose(a,b,atol=2e-6)


def test_shift_penalizes_clipped_voxels():
    a=np.zeros((5,3,3),bool); a[4,1,1]=True; a[2,1,1]=True
    b,lost=r.place(a,1); assert lost==1 and b[3,1,1]
    metrics=r.score(b,b,lost); assert metrics['dice']==pytest.approx(2/3) and metrics['iou']==.5


def test_reserved_fold_never_loads_native(tmp_path):
    with pytest.raises(ValueError,match='Reserved'):
        r.load_canonical({'split':'test'}, {}, tmp_path, {})
