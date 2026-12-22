import json
import numpy as np
import pytest
from src.segmentation.experiments import h1b_cortical_audit as h


def test_spatial_partitions_and_bright_omission():
    im=np.zeros((20,20),np.uint8); ref=np.zeros_like(im); ref[2:12,2:12]=1
    ref[12:15,2:12]=2; ref[15:17,2:12]=3
    rc=np.zeros(im.shape,bool); rc[1:18,1:18]=True
    cap=rc.copy(); cap[2:6,2:12]=False
    pred=ref.copy(); pred[~cap]=0; pred[6:10,2:12]=2
    pred[12,2:12]=1; pred[1,2:12]=1
    cap[0,:10]=True; pred[0,:10]=1
    im[2:6,2:12]=240; im[6:10,2:12]=150; im[10:12,2:12]=30
    r=h.spatial(im,pred,ref,cap,rc)
    assert r['reference_px']==100 and r['missed_px']==80
    assert r['missed_outside_capsule_px']==40 and r['missed_as_medulla_px']==40
    assert r['added_px']==30 and r['added_other_tissue_px']==10
    assert r['added_unknown_inside_reader_px']==10 and r['added_outside_reader_px']==10
    assert r['recall_bright']==0 and r['recall_other']==pytest.approx(1/3)
    assert r['omitted_minus_retained_gray'] is None  # only 20 retained pixels
    assert r['bright_px']==40  # ties retained


def test_spatial_constant_and_invalid_capsule():
    im=np.full((8,8),70,np.uint8); ref=np.ones_like(im); cap=np.ones(im.shape,bool)
    r=h.spatial(im,ref,ref,cap,cap)
    assert r['recall_bright']==1 and r['recall_other'] is None
    assert r['omitted_mean_gray'] is None
    cap[0,0]=False
    with pytest.raises(ValueError): h.spatial(im,ref,ref,cap,np.ones_like(cap))


def measurements():
    rows=[]
    for e,f,bias in [('e1','a',2),('e1','b',4),('e2','c',8),('e3','d',100)]:
        for m in h.MODELS:
            for s in h.SEEDS:
                for ref,sign in [('A1_50',1),('A2_49',-1)]:
                    v=sign*bias*(1 if m=='G3b' else .5)
                    if f=='d' and m=='G6g_mean' and s==42: v=None
                    rows.append(dict(erosion=0,feature='mean_gray',model=m,seed=s,reference=ref,exam=e,filename=f,error=v))
        rows.append(dict(erosion=0,feature='mean_gray',model='A2_vs_A1',seed=0,reference='paired_49',exam=e,filename=f,error=6))
    return rows


def test_matched_mae_no_cancellation_equal_exam_weights():
    summary,contrasts=h.matched_errors(measurements(),bootstrap=100)
    by={r['model']:r for r in summary}
    assert by['G3b']['n_valid_images']==3 and by['G3b']['n_valid_exams']==2
    assert by['G3b']['bias']==0 and by['G3b']['mae']==5.5
    assert by['G6g_mean']['mae']==2.75 and by['A2_vs_A1']['mae']==6
    c=next(r for r in contrasts if r['model']=='G6g_mean' and r['control']=='G3b')
    assert c['delta_mae']==-2.75


def test_matched_missing_duplicate_and_empty():
    rows=measurements()
    with pytest.raises(ValueError,match='Duplicate'): h.matched_errors(rows+[rows[0]],bootstrap=10)
    with pytest.raises(ValueError,match='Missing'): h.matched_errors(rows[1:],bootstrap=10)
    for r in rows: r['error']=None
    summary,_=h.matched_errors(rows,bootstrap=10)
    assert all(r['mae'] is None and r['n_valid_images']==0 for r in summary)


def test_verify_seal_nested_and_corruption(tmp_path):
    f=tmp_path/'payload'; f.write_bytes(b'test')
    sub=tmp_path/'exports'; sub.mkdir(); g=sub/'complete.json'; g.write_text('{}')
    mark=tmp_path/'complete.json'; mark.write_text(json.dumps({'sha256':{'payload':h.digest(f),'exports/complete.json':h.digest(g)}}))
    assert h.verify_seal(tmp_path)==h.digest(mark)
    f.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Changed'): h.verify_seal(tmp_path)
    f.unlink()
    with pytest.raises(ValueError,match='Missing'): h.verify_seal(tmp_path)


def test_spatial_report_common_availability():
    rows=[]
    for r in ('A1','A2'):
        for m in h.MODELS:
            for s in h.SEEDS:
                for e,f in [('e1','a'),('e2','b')]:
                    d={k:.5 for k in ('recall_all','recall_bright','recall_other','omitted_outside_fraction','omitted_inside_fraction',
                        'omitted_minus_retained_gray','omitted_minus_retained_std')}
                    if f=='b' and m=='G6g_mean': d['recall_bright']=None
                    rows.append(dict(reader=r,model=m,seed=s,exam=e,filename=f,**d))
    summary,contrasts=h.spatial_report(rows,bootstrap=100)
    assert all(r['n_valid_images']==1 for r in summary if r['metric']=='recall_bright')
    assert all(r['delta']==0 for r in contrasts)
