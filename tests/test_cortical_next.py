import numpy as np
import pytest
from src.segmentation.experiments import cortical_next as n


def test_recover_nested_and_protect_other_classes():
    p=np.zeros((20,20),np.uint8); cap=np.ones_like(p,bool); cap[:,0]=False
    p[6:14,6:14]=1; p[5,6:14]=2; p[14,6:14]=3
    z=np.full((4,20,20),-2.,np.float32); np.put_along_axis(z,p[None].astype(int),0.,axis=0)
    z[1,6:14,5]=-.2; z[1,6:14,14]=-.7; z[2,6:14,14]=-.5
    masks,r=n.recover(z,p,cap)
    assert r>=1 and (masks[n.MARGINS[0][0]][6:14,5]==1).all()
    for x in masks.values():
        assert np.array_equal(x[p>0],p[p>0]) and not x[~cap].any()
        assert not x[6:14,14].any()
    assert all(np.array_equal(masks[m],p) for m in (n.BASE,))
    z[:,10,10]=0; z[0,10,10]=5
    with pytest.raises(ValueError,match='reproduce'): n.recover(z,p,cap)


def test_recover_no_cortex_no_expansion():
    p=np.zeros((8,8),np.uint8); z=np.zeros((4,8,8),np.float32)
    assert all(not x.any() for x in n.recover(z,p,np.ones_like(p,bool))[0].values())


def test_additions_unknown_not_negative():
    b=np.zeros((3,4),np.uint8); p=b.copy(); p[0,:]=1
    ref=b.copy(); ref[0,0]=1; ref[0,1]=2; manual=np.ones_like(b,bool); manual[0,3]=False
    x=n.additions(b,p,ref,manual,np.ones_like(b,bool))
    assert x['add_cortex_px']==x['add_other_tissue_px']==x['add_unknown_px']==x['add_exterior_px']==1
    assert x['precision_known']==pytest.approx(1/3) and x['oracle_fraction']==1


def test_capacity_matching_no_reuse_monotone():
    c=np.array([8,0,4,6,0]); r=np.array([4,5,0,0,9]); prev=0
    for t in range(5):
        cw,rw,cost,_,mx=n.row_transport(c,r,t)
        assert (cw<=c).all() and (rw<=r).all() and cw.sum()==rw.sum() and cw.sum()>=prev and mx<=t and cost<=t*cw.sum()
        prev=cw.sum()
    assert prev==18


def test_near_recovers_disjoint_shared_rows():
    lab=np.zeros((400,20),np.uint8); lab[20:60,:8]=1; lab[62:102,10:]=3
    # Two large bands overlap only after allowing a bounded row displacement.
    im=np.zeros_like(lab); im[lab==1]=40; im[lab==3]=80; cap=np.ones_like(lab,bool)
    d={x['method']:x for x in n.adaptive(im,lab,3,cap,0)}
    assert d['matched_rows']['ratio_pct'] is None
    assert d['near_05']['ratio_pct']==50 and d['near_05']['max_offset_px']<=20
    assert d['near_05']['matched_weight_px']>=d['near_02']['matched_weight_px']


def test_exact_and_near_constant_ratio_and_no_outside():
    lab=np.zeros((100,20),np.uint8); lab[10:90,:8]=1; lab[10:90,10:]=2
    im=np.full_like(lab,255); im[lab==1]=30; im[lab==2]=60; cap=np.ones_like(lab,bool)
    d=n.adaptive(im,lab,2,cap,1); im[lab==0]=0
    assert n.adaptive(im,lab,2,cap,1)==d and all(x['ratio_pct']==50 for x in d)
    assert d[1]['matched_weight_px']==d[2]['matched_weight_px']


def test_sectors_same_geometry_all_pixels_and_degenerate():
    cap=np.zeros((50,70),bool); cap[20:30,5:65]=True
    s,m=n.sectors(cap); assert m['status']=='ok' and m['axis_x']>0
    assert np.all(s[:,0]==1) and np.all(s[:,-1]==3) and set(np.unique(s))=={1,2,3}
    x=np.ones((20,20),bool); assert not n.sectors(x)[0].any()


def test_sector_metrics_include_reference_outside_capsule_and_missing():
    cap=np.zeros((50,70),bool); cap[20:30,5:65]=True; s,m=n.sectors(cap)
    lab=np.zeros(cap.shape,np.uint8); lab[5:10,:]=1
    im=np.zeros(cap.shape,np.uint8); im[lab==1]=40
    def desc(x,mask): return dict(area_px=int(mask.sum()),roi_valid=bool(mask.any()),mean_gray=float(x[mask].mean()) if mask.any() else None)
    d=list(n.sector_values(im,lab,s,desc)); assert sum(r['area_px'] for _,r in d)==(lab==1).sum()
    assert sum(r['area_fraction'] for _,r in d)==pytest.approx(1)
    assert all(r['mean_gray']==40 for _,r in d)
    assert all(r['area_px'] is None for _,r in n.sector_values(im,lab,np.zeros_like(s),desc))


def test_preview_intensity_map(tmp_path):
    from src.segmentation.experiments.cortical_next_audit import preview_image
    im=np.tile(np.arange(100,dtype=np.uint8),(40,1)); cap=np.zeros_like(im,bool); cap[10:30,5:95]=True
    s,_=n.sectors(cap); lab=cap.astype(np.uint8)
    p=preview_image(im,lab,s)
    assert p.shape==(104,300,3) and np.all(p[32:72,200:][~cap]==30)
    assert np.any(p[-27:-19,216:284]!=0)


def test_method_comparisons_use_common_paired_cases():
    from types import SimpleNamespace
    from src.segmentation.experiments.cortical_next_audit import method_comparisons
    def avg(v,e): return (float(np.mean(v)),0.,0.) if v else (None,None,None)
    ar=SimpleNamespace(models=('M',),seeds=(42,123),stats=SimpleNamespace(exam_stats=avg))
    rows=[]
    for comp,_ in n.h2.COMPARISONS:
        for er in (0,1):
            for metric in n.h2.METRICS:
                for m,seeds,refs in [('M',(42,123),('A1_50','A2_49')),('A2_vs_A1',(0,),('paired_49',))]:
                    for seed in seeds:
                        for ref in refs:
                            for case in ('a','b'):
                                for method in n.METHODS:
                                    value={'global':3,'matched_rows':2,'near_02':1,'near_05':.5}[method]
                                    if case=='b' and method=='matched_rows': value=None
                                    rows.append(dict(model=m,seed=seed,reference=ref,exam=case,filename=case,erosion=er,
                                        feature=f'{comp}__{method}__{metric}',error=value))
    out=method_comparisons(ar,rows)
    assert all(r['n_valid_images']==1 and r['delta_mae']==-1 for r in out if r['method']=='near_02' and r['control']=='matched_rows')
    assert all(r['n_valid_images']==2 and r['delta_mae']==-2 for r in out if r['method']=='near_02' and r['control']=='global')
