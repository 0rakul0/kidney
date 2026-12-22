import gzip
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import affine_transform

from src.reconstruction import trusted_blocks as b
from src.reconstruction import prepare_trusted as prep


class LimitedProxy:
    def __init__(self, data, budget):
        self.data, self.shape, self.budget = data, data.shape, budget
        self.max_read = 0
    def __array__(self, *args, **kwargs):
        raise AssertionError('Full native array conversion forbidden')
    def __getitem__(self, key):
        a = self.data[key]
        self.max_read = max(self.max_read, a.size)
        assert a.size <= self.budget
        return a


def case():
    x,y,z=np.indices((23,29,35))
    mask=(((x-11)/7)**2+((y-14)/10)**2+((z-17)/13)**2<=1).astype(np.uint8)*255
    aff=np.array([[1.1,.2,0,12],[-.3,1.7,.1,-20],[.15,0,2.,5],[0,0,0,1.]])
    return mask,aff


def test_native_geometry_exact_and_bounded():
    mask,aff=case(); p=LimitedProxy(mask,137)
    g,c,axes=b.geometry(p,aff,budget=137)
    points=np.argwhere(mask>0)@aff[:3,:3].T+aff[:3,3]
    eig,ref_axes=np.linalg.eigh(np.cov(points.T))
    assert np.allclose(c,points.mean(0))
    assert np.allclose(np.abs(axes.T@ref_axes),np.eye(3),atol=1e-9)
    assert np.allclose([g['minor_mm'],g['intermediate_mm'],g['major_mm']],np.ptp(points@ref_axes,axis=0))
    assert g['volume_mm3']==pytest.approx(len(points)*abs(np.linalg.det(aff[:3,:3])))
    assert not g['touches_border'] and p.max_read<=137
    mask[0,0,0]=1
    assert b.geometry(p,aff,budget=137)[0]['touches_border']


def test_canonical_matches_scipy_with_oblique_affine():
    mask,aff=case(); p=LimitedProxy(mask,157)
    _,c,axes=b.geometry(p,aff,budget=157)
    grid=(39,41,45); step=1.3
    inv=np.linalg.inv(aff)
    matrix=inv[:3,:3]@axes*step
    offset=inv[:3,:3]@(c-axes@(np.array(grid)//2*step))+inv[:3,3]
    ref=affine_transform(mask,matrix,offset=offset,output_shape=grid,order=0,prefilter=False)>0
    out=b.canonical(p,aff,c,axes,grid,step,budget=157)
    assert np.array_equal(ref,out) and p.max_read<=157


def test_invalid_native_label_detected():
    mask,aff=case(); mask[-1,-1,-1]=2
    with pytest.raises(ValueError,match='labels'):
        b.geometry(LimitedProxy(mask,137),aff,budget=137)


def test_test_fold_header_only(monkeypatch,tmp_path):
    class HeaderOnly:
        shape=(1000,1000,1000)
        affine=np.eye(4)
        header=SimpleNamespace(get_xyzt_units=lambda: ('mm','unknown'))
        @property
        def dataobj(self):
            raise AssertionError('Test voxels must not be accessed')
    monkeypatch.setitem(sys.modules,'nibabel',SimpleNamespace(load=lambda _:HeaderOnly()))
    r=dict(patient='200',side='R',fold=5,split='test',image=tmp_path/'im.nii.gz',mask=tmp_path/'mask.nii.gz')
    info,*rest=prep.inspect(r)
    assert info['split']=='test' and rest==[None]*4 and 'volume_mm3' not in info


def test_temp_decompression_cleanup(monkeypatch,tmp_path):
    path=tmp_path/'a.nii.gz'; payload=b'fake nifti bytes'*100
    with gzip.open(path,'wb') as f: f.write(payload)
    native=SimpleNamespace(shape=(2,3,4),affine=np.eye(4),dataobj=SimpleNamespace(offset=0),get_data_dtype=lambda:np.dtype('uint8'))
    paths=[]
    def load(p,**kwargs):
        paths.append(Path(p)); assert paths[-1].read_bytes()==payload
        assert kwargs==dict(mmap=False,keep_file_open=False)
        return native
    monkeypatch.setitem(sys.modules,'nibabel',SimpleNamespace(load=load))
    with b.open_native(path,native,tmp_path) as proxy:
        assert paths[-1].exists() and proxy is native.dataobj
    assert not paths[-1].exists() and path.exists()


@pytest.mark.parametrize('bad', [2., 127., -0.01, np.nan, np.inf, -np.inf])
def test_reject_invalid_consensus_values(bad):
    values=np.array([0.,1.,bad],dtype=np.float64).reshape(3,1,1)
    with pytest.raises(ValueError,match='labels'):
        b.read_binary(values,np.zeros(3,dtype=int),np.array(values.shape))


def test_threshold_and_rounding_and_byte_values():
    values=np.array([-1e-7,0.,1e-7,.49,.5,.51,1.-1e-7,1.+1e-7,255.,255.+1e-4]).reshape(10,1,1)
    actual=b.read_binary(values,np.zeros(3,dtype=int),np.array(values.shape)).ravel()
    assert actual.tolist()==[False,False,False,False,True,True,True,True,True,True]


def test_fractional_consensus_geometry_and_resampling():
    mask,aff=case(); binary=mask>0
    values=np.where(binary,.9999999,.0000001).astype(np.float32)
    values[0,0,0]=.49
    values[11,14,17]=.50
    proxy=LimitedProxy(values,137)
    g,c,axes=b.geometry(proxy,aff,budget=137)
    reference,rc,ra=b.geometry(binary,aff,budget=137)
    assert g['foreground_voxels']==int(binary.sum())
    assert g['volume_mm3']==reference['volume_mm3']
    assert np.allclose(c,rc) and np.allclose(axes,ra)
    assert g['mask_intermediate_voxels']==2
    assert g['mask_nonexact_voxels']==values.size
    assert g['mask_255_voxels']==0
    assert g['mask_threshold']==.5
    assert g['mask_value_min']==float(values.min()) and g['mask_value_max']==float(values.max())
    grid=(39,41,45)
    assert np.array_equal(b.canonical(proxy,aff,c,axes,grid,1.3,budget=137),b.canonical(binary,aff,c,axes,grid,1.3,budget=137))
