import numpy as np
import pytest
import torch
from src.segmentation.experiments import g6h_supervision as g


def test_unknown_and_other_tissues_per_reader():
    labels=torch.tensor([[[0,1,2,3,0,0]]]); manual=torch.tensor([[[1,1,1,1,0,1]]],dtype=torch.bool)
    cap=torch.tensor([[[1,1,1,1,1,0]]],dtype=torch.bool)
    y,legacy=g.supervision(labels,manual,cap,g.ARMS[0]); _,masked=g.supervision(labels,manual,cap,g.ARMS[1])
    assert y.flatten().tolist()==[False,True,False,False,False,False]
    assert legacy.flatten().tolist()==[True,True,True,True,True,False]
    assert masked.flatten().tolist()==[False,True,True,True,True,False]


def test_masked_gradient_no_unknown_supervision():
    z=torch.zeros(1,4,1,3,requires_grad=True); delta=torch.zeros(1,1,1,3)
    cap=torch.ones_like(delta,dtype=torch.bool); lab=torch.tensor([[[0,1,2]]])
    loss=g.cortical_loss(z,delta,cap,[(lab,cap[:,0])],g.ARMS[1]); loss.backward()
    assert torch.all(z.grad[0,:,0,0]==0) and z.grad[0,1,0,1]<0 and z.grad[0,1,0,2]>0
    assert g.cortical_loss(z,delta,cap,[(torch.zeros_like(lab),cap[:,0])],g.ARMS[1]) is None


def test_residual_initial_identity_limit_and_frozen_logits():
    torch.manual_seed(42); net=g.CorticalResidual(); z=torch.randn(1,4,8,9,requires_grad=True)
    guide=torch.rand(1,7,8,9); cap=torch.ones(1,1,8,9,dtype=torch.bool); cap[:,:,:,0]=False
    a,d=net(z,guide,cap); assert torch.equal(a,z) and not d.any()
    opt=torch.optim.AdamW(net.parameters(),lr=.01)
    lab=torch.ones(1,8,9,dtype=torch.long); lab[:,:,0]=0
    loss=g.cortical_loss(a,d,cap,[(lab,cap[:,0])],g.ARMS[1]); loss.backward(); opt.step()
    a,d=net(z,guide,cap)
    assert z.grad is None and d.abs().max()<=2 and not d[:,:,:,0].any()
    assert torch.equal(a[:,[0,2,3]],z[:,[0,2,3]]) and d.abs().sum()>0


def test_guard():
    b=dict(medulla_iou=.6,central_echo_complex_iou=.7)
    assert g.admissible(dict(medulla_iou=.595,central_echo_complex_iou=.7),b)
    assert not g.admissible(dict(medulla_iou=.5949,central_echo_complex_iou=.9),b)


def test_common_panel_exam_weighted_and_missing():
    rows=[]
    for m,scale in [('a',1),('b',.5)]:
        for s in (42,123):
            for e,f,v in [('e1','a',2),('e1','b',4),('e2','c',8),('e3','d',20)]:
                rows.append(dict(model=m,seed=s,exam=e,filename=f,reference='paired',metric='MAE',value=None if m=='b' and f=='d' else v*scale))
    summary,contrast=g.panel(rows,('a','b'),(42,123),(('b','a'),),bootstrap=50)
    assert summary[0]['mean']==5.5 and summary[0]['n_valid_images']==3 and contrast[0]['delta']==-2.75
    with pytest.raises(ValueError,match='Incomplete'): g.panel(rows[:-1],('a','b'),(42,123),(('b','a'),))


def test_omission_audit_exact_partition():
    rows=[]
    for reader,n,exams in [('A1',50,40),('A2',49,39)]:
        for i in range(n):
            for seed in (42,123,2026):
                rows.append(dict(model=g.BASE,seed=seed,reader=reader,exam=str(i%exams),filename=str(i),reference_px=100,
                    retained_px=60,missed_px=40,missed_outside_capsule_px=10,missed_inside_capsule_px=30,
                    missed_as_unknown_inside_px=5,missed_as_medulla_px=20,missed_as_cec_px=5,
                    added_px=12,added_unknown_inside_reader_px=7,added_other_tissue_px=3,added_outside_reader_px=2))
    out=g.omission_audit(rows); assert len(out)==14 and out[0]['fraction_of_reference']==pytest.approx(.1)
    rows[-1]['missed_as_cec_px']=6
    with pytest.raises(ValueError,match='partition'): g.omission_audit(rows)


def test_train_arm_cpu_smoke(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from pathlib import Path
    from src.segmentation.experiments import g6h1_train as r
    import cv2
    monkeypatch.setattr(r,'ROOT',tmp_path/'runs'); r.ROOT.mkdir()
    monkeypatch.setattr(r,'G6G',tmp_path/'g6g')
    monkeypatch.setattr(r,'EPOCHS',2); monkeypatch.setattr(r,'PATIENCE',1)
    def seal(folder):
        (folder/'complete.json').write_text(json.dumps({'sha256':{p.relative_to(folder).as_posix():r.a.digest(p) for p in folder.rglob('*') if p.is_file() and p.name!='complete.json'}}))
    def scores(pred,case,ref,model,seed):
        y=ref[0]; iou=[]
        for c in (1,2,3):
            u=((pred==c)|(y==c)).sum(); iou.append(float(((pred==c)&(y==c)).sum()/max(1,u)))
        return [dict(reference='A1_50',cortex_iou=iou[0],medulla_iou=iou[1],central_echo_complex_iou=iou[2],mean_foreground_iou=float(np.mean(iou)))]
    def full_labels(p,case):
        out=p.argmax(0).cpu().numpy().astype(np.uint8); out[~case[2]]=0; return out
    fake=SimpleNamespace(d=SimpleNamespace(DEVICE='cpu',full_labels=full_labels),cv2=cv2,
        o=SimpleNamespace(set_seed=torch.manual_seed,pipe=SimpleNamespace(read_gray=lambda p:cv2.imread(str(p),0))),
        old=SimpleNamespace(atomic_json=lambda p,v:p.write_text(json.dumps(v)),atomic_torch=lambda p,v:torch.save(v,p)),
        metric_rows=scores,state_cpu=lambda m:{k:v.detach().cpu().clone() for k,v in m.state_dict().items()},seal=seal)
    cases=[]; guides=[]; refs={}; cache=r.ROOT/'logits_s42'; cache.mkdir()
    maskdir=r.G6G/f'{g.BASE}_s42'/'exports'/'masks'; maskdir.mkdir(parents=True)
    for i in range(2):
        label=np.ones((8,8),np.uint8); label[:,4:6]=2; label[:,6:]=3; label[0,:]=0
        cap=np.ones((8,8),bool); z=np.zeros((4,8,8),np.float32)
        z[1,:,:3]=1; z[2,:,3:6]=1; z[3,:,6:]=1
        name=f'{i}.png'; case=({'filename':name},np.zeros((8,8),np.uint8),cap,label,np.s_[:,:]); cases.append(case)
        guides.append(np.ones((7,8,8),np.float32)*.5); refs[i]=(label,cap,label.copy(),cap.copy(),True)
        np.save(cache/f'{i}.npy',z); cv2.imwrite(str(maskdir/name),z.argmax(0).astype(np.uint8))
    seal(cache)
    baseline,_=r.evaluate(fake,None,g.BASE,42,cache,cases,guides,refs,[1],replay=True)
    for mode in g.ARMS:
        out=r.train_arm(fake,mode,42,cache,cases,guides,refs,[0],[1],baseline)
        assert (out/'masks'/'1.png').exists() and r.b.verify_seal(out)
        assert r.train_arm(fake,mode,42,cache,cases,guides,refs,[0],[1],baseline)==out
