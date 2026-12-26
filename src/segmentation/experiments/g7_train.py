"""G7 pilot on frozen G3b, fixed development split; no test access."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from . import distill_native_inner as d, human_consensus as human
from .anatomical_fusion import GuidedFamily, pack_guides
from .family_f import FamilyF
from .family_hybrid import specialist_losses
from .g5_g6_experiments import atomic_torch, atomic_json, readers_for
from .g6f_topology import metric_rows
from .g7_model import G7Family
from .a3_review import ROOT as A3_ROOT, load_review

SOURCE=Path("results/native_capsule_04")
BASE=Path("results/family_g_03")
ROOT=Path("results/family_g_16")
ARMS={"control":(32,False,False),"G7a":(32,True,False),
      "G7b":(64,True,False),"G7c":(64,True,True)}

def run(arm,seed,epochs,root,a3_root):
    o=d.oof
    width,perception,use_a3=ARMS[arm]
    if not torch.cuda.is_available() or epochs<1:
        raise ValueError("Require CUDA and positive epochs")
    out=root/f"{arm}_s{seed}"
    cases,inputs,_=d.read_native(SOURCE,check_student=False)
    train=[i for i,c in enumerate(cases) if c[0]["split"]=="train"]
    val=[i for i,c in enumerate(cases) if c[0]["split"]=="val"]
    if not train or not val or len(train)+len(val)!=len(cases):
        raise ValueError("Invalid development split")
    if {cases[i][0]["exam_id"] for i in train}&{cases[i][0]["exam_id"] for i in val}:
        raise ValueError("Exam leakage")
    folder=BASE/f"G3b_F8_k3_deform_a0.5_s{seed}"
    best=folder/"best.pth"
    if d.digest(best)!=json.loads((folder/"summary.json").read_text())["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    gd=BASE/"guides_k3_deform"
    gp=json.loads((gd/"protocol.json").read_text())
    if (gp["protocol"]["source_sha256"]!=d.digest(SOURCE/"folds.csv")
        or gp["protocol"].get("train_only") is not True
        or d.digest(gd/"guides.npz")!=gp["sha256"]["guides.npz"]):
        raise ValueError("Guide provenance mismatch")
    with np.load(gd/"guides.npz",allow_pickle=False) as a:
        guides=[a[str(i)] for i in range(len(cases))]
    revisions={}
    hashes={}
    if use_a3:
        for i in train:
            row,image,kidney,original,crop=cases[i]
            y=load_review(a3_root,row["filename"],image,original)
            if y is not None:
                revisions[i]=torch.from_numpy(np.where(kidney[crop],y[crop],0).astype(np.uint8))
                hashes[row["filename"]]=hashlib.sha256(y.tobytes()).hexdigest()
        if not revisions:
            raise ValueError("G7c requires approved A3 training annotations")
    refs,reader_hashes=readers_for(cases)
    meta=dict(arm=arm,seed=seed,width=width,perception=perception,epochs=epochs,
        a3_hashes=hashes,base_sha256=d.digest(best),folds_sha256=d.digest(SOURCE/"folds.csv"),
        guide_sha256=d.digest(gd/"guides.npz"),test_access=False,batch=1,
        selection="A1 native full-image mean foreground IoU",precision="fp32",
        perception_input="legacy CLAHE channel",lr=.0003,
        reader_hashes=reader_hashes, selection_includes_epoch_zero=True,
        code_sha256={n:d.digest(Path(__file__).with_name(n)) for n in ("g7_train.py","g7_model.py","g7_perception.py","a3_review.py")},
        loss="soft Dice + 0.1 expert supervision + 0.01 correction L1",
        perception_backend="torch_device_v2" if perception else "disabled")
    if perception:
        meta["code_sha256"]["g7_perception_cuda.py"]=d.digest(Path(__file__).with_name("g7_perception_cuda.py"))
    protocol=out/"protocol.json"
    resume=out/"resume.pth"
    summary=out/"summary.json"
    if out.exists():
        if not protocol.is_file():
            raise ValueError("Existing run has no protocol: "+str(out))
        stored=json.loads(protocol.read_text())
        # Accept the completed, archived control only: perception was disabled.
        # Never resume old CPU-map runs with the new feature definitions.
        compatible=dict(meta,code_sha256=dict(meta["code_sha256"],
            **{"g7_train.py":"52ef4c742ceb74755679d2f6732aa35a39d2dd6556a50d037639a6f786d82919",
               "g7_model.py":"c15e7281e90288de2b25a9a7b65d4ff2f987135d485efd9fd0e66fae32013c0b"}))
        compatible.pop("perception_backend")
        legacy_control=(arm=="control" and summary.is_file() and stored==compatible)
        if stored!=meta and not legacy_control:
            raise ValueError("Existing run protocol differs; use a new --root: "+str(out))
        if summary.exists():
            done=json.loads(summary.read_text())
            if d.digest(out/"best_adapter.pth")!=done["sha256"]:
                raise ValueError("Completed adapter checksum mismatch")
            print("Already completed:",out,flush=True)
            return
    else:
        out.mkdir(parents=True,exist_ok=False)
        atomic_json(protocol,meta)
    extra,paired=human.prepare(cases,out)
    o.set_seed(seed)
    base=GuidedFamily(FamilyF(8),"G3b",.5)
    base.load_state_dict(torch.load(best,map_location="cpu",weights_only=True))
    net=G7Family(base,width,perception).cuda()
    print("Device:",torch.cuda.get_device_name(),"perception:",meta["perception_backend"],flush=True)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.0003)
    def adapter_state():
        return {k:v.detach().cpu().clone() for k,v in net.state_dict().items() if not k.startswith("base.")}
    def restore_adapter(state):
        if state.keys()!=adapter_state().keys():
            raise ValueError("Resume adapter keys mismatch")
        net.load_state_dict(state,strict=False)
    history=[]
    best_score=-1.
    selected=0
    best_state=None
    start=0
    if resume.exists():
        saved=torch.load(resume,map_location="cpu",weights_only=True)
        if saved["protocol_sha256"]!=d.digest(protocol):
            raise ValueError("Resume protocol checksum mismatch")
        restore_adapter(saved["adapter"])
        opt.load_state_dict(saved["optimizer"])
        history=saved["history"]
        best_score,selected,best_state=saved["best_score"],saved["selected"],saved["best_state"]
        start=saved["epoch"]+1
        if not 1<=start<=epochs+1 or [r["epoch"] for r in history]!=list(range(start)):
            raise ValueError("Invalid resume history")
        for e in range(start):
            if not (out/f"val_{e}.csv").is_file():
                raise ValueError("Missing completed epoch metrics")
        print("Resuming:",out,"epoch",start,flush=True)
    for epoch in range(start,epochs+1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick=time.perf_counter()
        if epoch:
            net.train()
            rng=torch.Generator().manual_seed(seed+1000*epoch)
            for j in torch.randperm(len(train),generator=rng).tolist():
                i=train[j]
                x,y,valid=o.collate([inputs[i]])
                b=human.pack([extra[i]],y.shape,False,x.device)
                if i in revisions:
                    y=human.pack([revisions[i]],y.shape,False,x.device).long()
                    b=y
                g=pack_guides([guides[i]],x.shape[-2:],x.device)
                opt.zero_grad(set_to_none=True)
                z,aux=net(x,[tuple(inputs[i].shape[1:])],guide=g,return_aux=True)
                loss=human.human_dice(z,y,b,valid,"soft")
                loss=loss+.1*specialist_losses(aux,z,y,b,valid,x[:,2]>.5,5)["train_experts"]
                loss=loss+.01*aux["delta"].abs().sum()/(4*(x[:,2]>.5).sum().clamp_min(1))
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
        net.eval()
        rows=[]
        with torch.no_grad():
            for i in val:
                x,_,_=o.collate([inputs[i]])
                g=pack_guides([guides[i]],x.shape[-2:],x.device)
                h,w=inputs[i].shape[1:]
                z=net(x,[(h,w)],guide=g)
                pred=d.full_labels(z[0,:,:h,:w].softmax(0).cpu(),cases[i])
                rows.extend(metric_rows(pred,cases[i],refs[i],arm,seed))
                if epoch==0:
                    baseline=base(x,[(h,w)],guide=g)
                    if not torch.equal(z,baseline):
                        raise ValueError("Epoch zero must exactly replay frozen backbone")
        score=float(np.mean([r["mean_foreground_iou"] for r in rows if r["reference"]=="A1_50"]))
        if not np.isfinite(score):
            raise ValueError("Invalid validation score")
        o.write_csv(out/f"val_{epoch}.csv",rows)
        torch.cuda.synchronize()
        history.append(dict(epoch=epoch,mean_foreground_iou=score,
            seconds=time.perf_counter()-tick,peak_mib=torch.cuda.max_memory_allocated()/2**20))
        if score>best_score:
            best_score=score
            selected=epoch
            best_state=adapter_state()
        atomic_torch(resume,dict(epoch=epoch,adapter=adapter_state(),optimizer=opt.state_dict(),
            history=history,best_score=best_score,selected=selected,best_state=best_state,
            protocol_sha256=d.digest(protocol)))
        o.write_csv(out/"history.csv",history)
        print(arm,seed,epoch,score,round(history[-1]["seconds"],1),"s",
              round(history[-1]["peak_mib"]),"MiB",flush=True)
    if best_state is None:
        raise ValueError("Missing selected adapter")
    o.write_csv(out/"history.csv",history)
    atomic_torch(out/"best_adapter.pth",best_state)
    atomic_json(summary,dict(epoch=selected,epochs_run=history[-1]["epoch"],mean_foreground_iou=best_score,
        sha256=d.digest(out/"best_adapter.pth")))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=tuple(ARMS),default="G7a")
    p.add_argument("--seed",type=int,choices=(42,123,2026),default=42)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--all-seeds",action="store_true")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--a3-root",type=Path,default=A3_ROOT)
    a=p.parse_args()
    from .g7_export import export_results
    seeds=(42,123,2026) if a.all_seeds else (a.seed,)
    for seed in seeds:
        run(a.arm,seed,a.epochs,a.root,a.a3_root)
    export_results(a.root,a.arm,seeds)

if __name__=="__main__":
    main()
