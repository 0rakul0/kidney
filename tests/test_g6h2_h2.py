import numpy as np
import pytest
from src.segmentation.experiments import g6h2_audit as g, h2_relative as h


def history(scores,allowed,selected):
    return [dict(epoch=i,loss='' if i==0 else 1/i,cortex_iou=c,medulla_iou=m,central_echo_complex_iou=s,
                 mean_foreground_iou=(c+m+s)/3,admissible=a,best_epoch=b)
            for i,((c,m,s),a,b) in enumerate(zip(scores,allowed,selected))]


def test_guard_rejection_vs_no_gain():
    rows=history([(.4,.5,.7),(.42,.49,.7),(.39,.5,.7)],[1,0,1],[0,0,0])
    r=g.inspect_history(rows,rows[0],rows[0]); assert r['status']=='cortical_gain_blocked_by_guard' and r['gain_epochs_blocked']==1
    rows[1]['cortex_iou']=.39
    assert g.inspect_history(rows,rows[0],rows[0])['status']=='no_positive_cortical_iou_gain'
    rows[1]['admissible']=1
    with pytest.raises(ValueError,match='Guard'): g.inspect_history(rows,rows[0],rows[0])


def test_selected_epoch_replayed():
    rows=history([(.4,.5,.7),(.41,.495,.7),(.40,.5,.7)],[1,1,1],[0,1,1])
    assert g.inspect_history(rows,rows[0],rows[1])['selected_epoch']==1
    with pytest.raises(ValueError): g.inspect_history(rows,rows[0],rows[0])


def test_same_row_weights_and_no_external_pixels():
    im=np.full((20,30),255,np.uint8); lab=np.zeros_like(im)
    lab[:10,:4]=1; lab[:10,10:25]=3; lab[10:,:15]=1; lab[10:,20:24]=3
    im[:10][lab[:10]==1]=40; im[:10][lab[:10]==3]=80
    im[10:][lab[10:]==1]=80; im[10:][lab[10:]==3]=160
    a,b=h.measure(im,lab,3,0)
    assert a['ratio_pct']!=pytest.approx(50)
    assert b['ratio_pct']==pytest.approx(50) and b['cortex_mean_gray']==60 and b['reference_mean_gray']==120
    assert b['matched_weight_px']==80 and b['matched_rows']==20
    im[lab==0]=0; assert h.measure(im,lab,3,0)==[a,b]


def test_non_overlapping_rows_no_fallback():
    im=np.full((20,20),100,np.uint8); lab=np.zeros_like(im); lab[:10,:]=1; lab[10:,:]=2
    a,b=h.measure(im,lab,2,0)
    assert a['ratio_pct']==100 and b['ratio_pct'] is None and b['status']=='insufficient_shared_rows'


def test_zero_reference_and_small_roi():
    lab=np.zeros((20,20),np.uint8); lab[:,:8]=1; lab[:,10:]=3
    im=np.zeros_like(lab); im[lab==1]=64
    a,b=h.measure(im,lab,3,1)
    assert all(r['ratio_pct'] is None and r['contrast_pct']==-100 and r['status']=='reference_mean_below_one' for r in (a,b))
    lab[lab==3]=0; lab[0,10:]=3
    assert all(r['status']=='insufficient_tissue' for r in h.measure(im,lab,3,0))


def test_erosion_and_input_validation():
    lab=np.zeros((20,20),np.uint8); lab[:,:8]=1; lab[:,10:]=2; im=np.full_like(lab,80)
    r=h.measure(im,lab,2,1)[1]; assert r['cortex_px']==18*6 and r['ratio_pct']==100
    with pytest.raises(ValueError): h.measure(im.astype(float),lab,2,1)
    with pytest.raises(ValueError): h.measure(im,lab,1,1)
    assert h.error(r,dict(r,ratio_pct=None))['ratio_pct'] is None
