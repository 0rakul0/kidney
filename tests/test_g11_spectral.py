import numpy as np
import pytest
from src.segmentation.spectral import wiener_preview, parameters_from_query

def test_preview_identity_and_no_mutation():
    x=np.random.default_rng(42).integers(0,256,(37,51),dtype=np.uint8)
    before=x.copy()
    assert np.array_equal(wiener_preview(x,strength=0),x)
    y=wiener_preview(x)
    assert y.shape==x.shape and y.dtype==x.dtype
    assert np.array_equal(x,before)
    assert not np.array_equal(y,x)

def test_constant():
    x=np.full((19,31),113,np.uint8)
    assert np.array_equal(wiener_preview(x,3,.001,1),x)

@pytest.mark.parametrize("params",[(0,.02,.5),(1,0,.5),(1,.02,2),(float("nan"),.02,.5)])
def test_invalid(params):
    with pytest.raises(ValueError):
        wiener_preview(np.ones((4,4),np.uint8),*params)

def test_query():
    assert parameters_from_query({"sigma":["2"],"k":[".01"],"strength":[".4"]})==(2,.01,.4)

def test_torch_spectral():
    torch=pytest.importorskip("torch")
    from src.segmentation.experiments.g11_spectral import spectral_maps
    for device in ["cpu"]+(["cuda"] if torch.cuda.is_available() else []):
        x=torch.rand(2,1,37,51,device=device)
        before=x.clone()
        y=spectral_maps(x,strength=0)
        assert y.shape==(2,4,37,51) and y.device==x.device
        assert torch.equal(y[:,0:1],x) and torch.equal(x,before)
        assert torch.isfinite(y).all() and (y>=0).all() and (y<=1).all()
        assert torch.allclose(spectral_maps(torch.full_like(x,.4))[:,0],torch.full_like(x[:,0],.4),atol=1e-5)
