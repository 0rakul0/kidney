import numpy as np
import pytest
from src.segmentation.experiments import cortical_quality as q, cortical_quality_audit as run


def test_capsule_bounded_connected_and_monotone():
    base=np.zeros((100,120),bool); base[20:80,20:80]=True
    prob=np.zeros(base.shape,np.float32); prob[19,30:45]=.4; prob[19,45:60]=.32; prob[17,40]=.9
    maps,r=q.expand_capsule(base,prob)
    assert r==3 and all(np.all(v[base]) for v in maps.values())
    assert maps['prob_035'][19,30] and not maps['prob_035'][19,45]
    assert maps['prob_030'][19,45] and not maps['prob_030'][17,40]
    assert np.all(maps['prob_035']<=maps['prob_030']) and np.all(maps['prob_030']<=maps['band_only'])
    assert not maps['band_only'][16,40]


def test_empty_capsule_abstains_and_invalid_probability():
    base=np.zeros((8,8),bool)
    assert all(not v.any() for v in q.expand_capsule(base,np.ones(base.shape))[0].values())
    with pytest.raises(ValueError): q.expand_capsule(base,np.full(base.shape,np.nan))


def test_capsule_recovered_reference_is_not_inner_prediction():
    base=np.zeros((8,8),bool); base[2:5,2:5]=True
    manual=base.copy(); manual[5,2:5]=True
    cortex=np.zeros_like(base); cortex[4:6,2:5]=True
    candidate=manual.copy(); candidate[6,2]=True
    v=q.capsule_values(base,candidate,manual,cortex)
    assert v['cortex_coverage']==1 and v['cortex_new_fraction']==.5 and v['added_precision']==.75
    assert v['added_exterior_fraction']==pytest.approx(1/12)


def test_overlap_partition_known_unknown_and_exterior():
    p=np.array([[1,1,1,1,0,0,0]],np.uint8); y=np.array([[1,0,2,0,1,1,0]],np.uint8)
    k=np.array([[1,1,1,1,1,0,0]],bool); m=np.array([[1,1,1,0,1,1,0]],bool)
    v=q.overlap_values(p,y,k,m,np.ones_like(k))
    assert [v[k] for k in ('hit_px','missed_inside_px','missed_outside_px','added_unknown_px','added_other_tissue_px','added_exterior_px')]==[1,1,1,1,1,1]
    assert v['recall']==pytest.approx(1/3) and v['precision_known']==pytest.approx(1/3)
    assert v['predicted_px']==4 and v['reference_px']==3


def test_intrinsic_availability_not_reference_accuracy():
    cap=np.ones((12,12),bool); labels=np.ones(cap.shape,np.uint8); sec=np.repeat(np.repeat(np.array([[1,2,3]],np.uint8),4,1),12,0)
    assert q.intrinsic_quality(labels,cap,sec)['availability']=='available_regions'
    labels[:,8:]=0
    assert q.intrinsic_quality(labels,cap,sec)['availability']=='partial_regions'
    assert q.intrinsic_quality(labels,cap,np.zeros_like(sec))['availability']=='unavailable_geometry'
    labels[:]=0
    assert q.intrinsic_quality(labels,cap,sec)['availability']=='insufficient_cortex'


def profile_fixture():
    key=dict(filename='a',exam='e',model='G3b',seed=42)
    g=[dict(**key,erosion=0,area_px=40,mean_gray=70),dict(**key,erosion=1,area_px=25,mean_gray=60)]
    r=[dict(**key,erosion=1,comparison=c,method=m,ratio_pct=70,difference_gray=30,contrast_pct=17.6,status='ok',
            matched_weight_px=40,cortex_matched_fraction=.5,reference_matched_fraction=.4,mean_abs_offset_px=0) for c,m in q.RELATIVE]
    r[-1].update(ratio_pct=None,status='insufficient_shared_rows')
    s=[dict(**key,sector=j,**{f:None if j==3 else 20 for f in q.REGION_FIELDS}) for j in (1,2,3)]
    a=[dict(**key,cortex_px=40,availability='partial_regions',valid_sectors=2,cortex_capsule_fraction=.4,unclassified_capsule_fraction=.3)]
    return g,r,s,a


def test_profile_preserves_missing_and_units_of_observation():
    rows,fields=q.build_profiles(*profile_fixture(),('area_px','mean_gray'))
    x=rows[0]
    assert x['seed']==42 and x['cortex__mean_gray']==70 and x['cortex_medulla__near_05__ratio_pct'] is None
    assert x['sector_3__p90_gray'] is None and x['qc_valid_sectors']==2
    assert x['profile_available_features']==len(fields)-8
    assert x['cortex_medulla__near_05__status']=='insufficient_shared_rows'


def test_profile_rejects_missing_duplicate_and_area_mismatch():
    g,r,s,a=profile_fixture()
    with pytest.raises(ValueError,match='Incomplete'): q.build_profiles(g,r[:-1],s,a,('area_px','mean_gray'))
    with pytest.raises(ValueError,match='Duplicate'): q.build_profiles(g,r+r[:1],s,a,('area_px','mean_gray'))
    a[0]['cortex_px']=39
    with pytest.raises(ValueError,match='area mismatch'): q.build_profiles(g,r,s,a,('area_px','mean_gray'))


def test_gallery_missing_reader_and_fixed_output():
    img=np.full((32,48),80,np.uint8); cap=np.zeros(img.shape,bool); cap[4:28,5:43]=True
    pred=np.zeros(img.shape,np.uint8); pred[5:9,6:40]=1
    sec,_=run.core.sectors(cap)
    v=run.gallery_image(img,cap,{(run.core.BASE,42):pred},[('A1',pred,cap)],sec,42)
    assert v.shape==(800,1760,3) and v.dtype==np.uint8
    assert np.unique(v.reshape(-1,3),axis=0).shape[0]>100
