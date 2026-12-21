import numpy as np
import pytest
from src.segmentation.experiments import g7_metrics as m


def manifest():
    rows=[]
    for split,n in (("train",234),("val",50),("test",51)):
        for i in range(n):
            rows.append(dict(filename=f"{split}_{i}.png",split=split,
                             exam_id=f"{split}_{i//2}",image_sha1=f"{split}_{i}"))
    folds=[dict(**r,held_out_fold=int(r["exam_id"].rsplit("_",1)[1])%3)
           for r in rows if r["split"]!="test"]
    return rows,folds


def test_partition_frozen_and_exam_grouped():
    rows,folds=manifest()
    a=m.validate_partition(rows,folds)
    b=m.validate_partition(rows[::-1],folds[::-1])
    assert a==b and len(a)==51
    assert len({(r["exam_id"],r["fold"]) for r in a})==26
    assert {r["fold"] for r in a}=={0,1,2}


@pytest.mark.parametrize("key",["exam_id","image_sha1"])
def test_reject_cross_split_overlap(key):
    rows,folds=manifest()
    rows[-1][key]=rows[0][key]
    with pytest.raises(ValueError):
        m.validate_partition(rows,folds)


def test_reject_changed_fold():
    rows,folds=manifest()
    folds[1]["held_out_fold"]=1
    with pytest.raises(ValueError):
        m.validate_partition(rows,folds)


def test_soft_overlap_and_empty_prediction():
    p=np.array([[1,0],[0,0]],bool)
    a=np.array([[.5,.5],[0,0]])
    assert m.overlap(p,a)==dict(dice=.5,iou=1/3,precision=.5,recall=.5)
    assert all(v==0 for v in m.overlap(np.zeros_like(p),a).values())
    with pytest.raises(ValueError):
        m.overlap(p,np.zeros_like(a))


def test_native_hd95():
    a=np.zeros((40,40),bool)
    b=a.copy()
    a[10,10]=True
    b[13,14]=True
    assert m.hd95(a,b)==pytest.approx(5.)
    assert m.hd95(a,a)==0.
    assert m.hd95(a,np.zeros_like(a)) is None


def test_scores_preserve_failures():
    a=np.zeros((8,8),np.uint8)
    a[1:3,1:3]=1
    a[3:5,3:5]=2
    a[5:7,5:7]=3
    p=a.copy()
    p[p==1]=0
    v=m.scores(p,a,a)
    assert v["cortex_iou"]==0.
    assert v["mean_foreground_iou"]==pytest.approx(2/3)
    assert v["cortex_hd95_px"] is None
    assert v["mean_foreground_hd95_px"] is None
    assert v["medulla_hd95_px"]==0.


def test_bootstrap_cluster_constant():
    lo,hi=m.bootstrap([.25,.25,.25],["A","A","B"])
    assert lo==pytest.approx(.25) and hi==pytest.approx(.25)
