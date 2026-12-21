import numpy as np
import pytest
from src.segmentation.experiments import continuous_guide as c


def sample(offset=0):
    yy,xx=np.indices((120,160))
    k=((xx-80)/65)**2+((yy-60)/47)**2<=1
    inside=((xx-80)/47)**2+((yy-60)/30)**2<=1
    y=np.where(k,np.where(inside,2,1),0).astype(np.uint8)
    y[(((xx-80-offset)/18)**2+((yy-60)/12)**2<=1)&k]=3
    return y,k


def test_continuous_geometry_and_reflection():
    y,k=sample(); a=c.describe(y,k)
    y,k=sample(30); b=c.describe(y,k)
    assert a[0]>b[0] and a[2]<b[2]
    assert np.allclose(a[1],b[1])
    assert np.allclose(b,c.describe(y[:,::-1],k[:,::-1]))


def test_unknown_bounds_not_invented_cortex():
    y,k=sample(); a=c.describe(y,k)
    assert a[6]==a[7]==1
    gap=(y==1)&(np.indices(y.shape)[0]==60)&(np.indices(y.shape)[1]>80)
    y[gap]=0
    b=c.describe(y,k)
    assert b[6]==0 and b[7]==1 and b[4]<b[5]
    y[gap]=2
    d=c.describe(y,k)
    assert d[6]==d[7]==0 and d[4]==d[5]


def test_missing_reader_fallback():
    a,k=sample(); b,_=sample(15)
    mean,first,second=c.reference(a,k,b,k,True)
    assert np.allclose(mean,(first+second)/2)
    mean,first,second=c.reference(a,k,np.zeros_like(b),k,False)
    assert second is None and np.array_equal(mean,first)
    with pytest.raises(ValueError):
        c.reference(a,k,np.zeros_like(b),k,True)


def record(name,exam,fold,value):
    return dict(name=name,exam=exam,fold=fold,vector=np.full(len(c.FIELDS),value))


def test_exam_weight_and_leakage():
    rows=[record(str(i),'a',0,0.) for i in range(10)]+[record('b','b',0,1.),record('c','c',1,1.)]
    prior,scale,sd=c.exam_statistics(rows)
    assert np.allclose(prior,2/3)
    assert [r['name'] for r in c.eligible(rows,'a',0)]==['c']
    assert [r['name'] for r in c.eligible(rows,'b',None) if r['exam']=='b']==[]


def test_estimate_and_insufficient_neighbors():
    rows=[record(str(i),str(i),i%3,i/10) for i in range(8)]
    ranks=[dict(name=r['name'],exam=r['exam'],score=1-i*.08) for i,r in enumerate(rows)]
    p,prior,scale,sd,neighbors,active=c.estimate(rows,ranks)
    assert active and len(neighbors)==8 and np.all(p<prior) and np.all(sd>=0)
    assert sum(n['weight'] for n in neighbors)==pytest.approx(1)
    p,prior,_,_,neighbors,active=c.estimate(rows,ranks[:4])
    assert not active and not neighbors and np.array_equal(p,prior)
    with pytest.raises(ValueError):
        c.estimate(rows,ranks+[dict(name='test',exam='test',score=1)])


def test_reranking_same_exam_budget_and_fallback():
    rows=[record('a','a',0,0),record('a2','a',0,1),record('b','b',1,0),record('c','c',2,1),record('d','d',1,1)]
    ranks=[dict(name=r['name'],exam=r['exam'],score=.90-i*.01) for i,r in enumerate(rows)]
    target=np.ones(len(c.FIELDS)); scale=np.full(len(c.FIELDS),.1)
    selected=c.rerank(ranks,rows,target,scale,k=3)
    assert {r['name'] for r in selected}=={'a2','c','d'}
    assert len({r['exam'] for r in selected})==3
    assert [r['name'] for r in c.rerank(ranks,rows,target,scale,False)]==['a','b','c']
