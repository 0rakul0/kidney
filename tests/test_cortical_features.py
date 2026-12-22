import numpy as np
import pytest
from src.segmentation.experiments import cortical_features as h


def test_constant_roi_and_no_external_pixels():
    im=np.full((20,20),255,np.uint8); m=np.zeros(im.shape,bool); m[4:16,4:16]=True; im[m]=64
    x=h.describe(im,m)
    assert x['area_px']==144 and x['mean_gray']==64 and x['entropy_bits']==0
    assert x['glcm_contrast']==0 and x['glcm_homogeneity']==1 and x['glcm_energy']==1
    assert h.describe(im,m,1)['area_px']==100
    im[~m]=0
    assert h.describe(im,m)==x


def test_small_and_empty_roi_is_missing():
    im=np.zeros((8,8),np.uint8); m=im>0
    x=h.describe(im,m)
    assert x['area_px']==0 and x['mean_gray'] is None and not x['roi_valid']
    assert h.pair_error(x,h.describe(im,~m))['mean_gray'] is None
    m[0,:]=True
    assert h.describe(im,m,1)['area_px']==0


def test_texture_direction_and_fixed_bins():
    im=np.tile(np.array([0,255]*10,np.uint8),(20,1)); m=np.ones(im.shape,bool)
    x=h.describe(im,m)
    assert x['mean_gray']==127.5 and x['entropy_bits']==pytest.approx(1.)
    # Horizontal and both diagonal offsets alternate, vertical offsets do not.
    alternating=20*19+2*19*19; total=alternating+19*20
    assert x['n_pairs']==total
    assert x['glcm_contrast']==pytest.approx(31**2*alternating/total)
    with pytest.raises(ValueError): h.describe(im.astype(float),m)


def test_exam_balance_seed_average_and_abstention():
    rows=[]
    for exam,name,errors in [('a','a1',[1.,-1.]),('a','a2',[3.,3.]),('b','b1',[8.,8.]),('c','c1',[None,3.])]:
        for seed,error in zip([42,123],errors):
            rows.append(dict(model='G3b',reference='A1',erosion=0,feature='mean_gray',exam=exam,filename=name,seed=seed,error=error))
    x=h.summarize_errors(rows,[42,123])[0]
    assert x['n_images']==4 and x['n_valid_images']==3 and x['n_valid_exams']==2
    assert x['bias']==pytest.approx((1.5+8)/2) and x['mae']==pytest.approx((2+8)/2)
    with pytest.raises(ValueError): h.summarize_errors(rows[:-1],[42,123])
