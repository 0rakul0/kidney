from types import SimpleNamespace
import numpy as np
import pytest
from src.segmentation.experiments import topology_guide as t


def sample(peripheral=False):
    yy, xx = np.indices((140, 170))
    cap = ((xx-85)/67)**2+((yy-70)/48)**2 <= 1
    inner = ((xx-85)/48)**2+((yy-70)/31)**2 <= 1
    y = np.where(cap, np.where(inner, 2, 1), 0).astype(np.uint8)
    cec = (((xx-(135 if peripheral else 85))/21)**2+((yy-70)/14)**2 <= 1)&cap
    y[cec] = 3
    return y, cap


def test_contained_and_peripheral():
    y,k=sample()
    a=t.describe(y,k)
    assert a['group']=='contained' and a['cortical_rim_fraction']>.95
    assert a['cec_enclosed_fraction']==1.
    y,k=sample(True)
    b=t.describe(y,k)
    assert b['group']=='peripheral' and b['q05_depth']<a['q05_depth']
    assert b['cec_enclosed_fraction']==0.


def test_unknown_and_missing_not_forced():
    y,k=sample()
    y[y==1]=0
    assert t.describe(y,k)['group']=='ambiguous'
    assert t.consensus('contained','peripheral')=='ambiguous'
    assert t.consensus('contained')=='contained'
    assert t.describe(np.zeros_like(y),np.zeros_like(k))['group']=='ambiguous'


def test_clipped_and_flip():
    y,k=sample()
    assert t.describe(y,k)==t.describe(y[:,::-1],k[:,::-1])
    assert t.describe(y[:,20:-20],k[:,20:-20])['clipped']
    assert t.describe(y[:,20:-20],k[:,20:-20])['group']=='ambiguous'


def test_exclude_whole_exam_and_fold():
    lib=[SimpleNamespace(exam='a',fold=0),SimpleNamespace(exam='b',fold=0),
         SimpleNamespace(exam='c',fold=1)]
    assert [d.exam for d in t.eligible(lib,'a',0)]==['c']
    assert [d.exam for d in t.eligible(lib,'a')]==['b','c']


def test_exam_balance_and_neighbors():
    rows=[dict(exam='a',name=str(i),group='contained',score=.8) for i in range(12)]
    rows += [dict(exam=str(i),name=str(i),group='peripheral',score=.8) for i in range(5)]
    assert np.allclose(t.prevalence(rows),[1/6,5/6,0])
    p,selected=t.neighbor_weights(rows)
    assert np.allclose(p,[1/6,5/6,0]) and len(selected)==6
    assert np.array_equal(t.neighbor_weights(rows[:12])[0],[0,0,1])


def test_joint_mass_mixture_and_fallback():
    base=np.zeros((7,8,12),np.float32)
    base[0]=1; base[4]=.2; base[5:]=.7
    g=np.zeros_like(base[:5]); g[2]=1; g[4]=.8
    p=t.mix(base,{'contained':g},[.5,.4,.1])
    assert np.allclose(p[0],.2) and np.allclose(p[2],.8)
    assert np.allclose(p[4],.5) and np.array_equal(p[5:],base[5:])
    assert np.array_equal(t.mix(base,{},[1,0,0]),base)
    assert np.allclose(t.mix(base,{'contained':g},[0,1,0]),base)
    with pytest.raises(ValueError):
        t.mix(base,{},[-1,0,1])


def test_enclosure_is_distinct_from_depth():
    y,k=sample()
    y[70, 85:] = np.where((y[70,85:]==1),0,y[70,85:])
    desc=t.describe(y,k)
    assert desc['group']=='contained'
    assert desc['cec_enclosed_fraction']==0.
