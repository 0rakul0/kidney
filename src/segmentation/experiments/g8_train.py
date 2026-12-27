"""G8a/b: confidence-weighted supervision ablation on the G7f architecture."""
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
from .g5_g6_experiments import atomic_torch, atomic_json, readers_for
from .g6f_topology import metric_rows
from .g7_wide_model import G7WideFamily
from .g7_perception_extended import CHANNELS
from .g8_supervision import targets, weighted_losses, VERSION, DISAGREEMENT_WEIGHT

SOURCE=Path("results/native_capsule_04")
BASE=Path("results/family_g_03")
ROOT=Path("results/family_g_17")
ARMS={"G8a":1.,"G8b":2.}

def run(arm,seed,epochs,root):
    o=d.oof
    width,channels=64,16
    cortex_weight=ARMS[arm]
    if not torch.cuda.is_available() or epochs<1:
        raise ValueError("Require CUDA and positive epochs")
    out=root/f"{arm}_s{seed}"
    cases,inputs,_=d.read_native(SOURCE,check_student=False)
    train=[i for i,c in enumerate(cases) if c[0]["split"]=="train"]
    val=[i for i,c in enumerate(cases) if c[0]["split"]=="val"]
    if len(train)!=234 or len(val)!=50 or len(train)+len(val)!=len(cases):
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
    refs,reader_hashes=readers_for(cases)
    revisions={}
    hashes={}
    audit=[]
    for i in train:
        row,image,kidney,original,crop=cases[i]
        a,ca,b,cb,_=refs[i]
        if not np.array_equal(a,original):
            raise ValueError("A1 mismatch")
        planes,stats=targets(a,ca,b,cb,kidney,crop)
        if not np.any(planes[2]>0):
            raise ValueError("No supervised pixels: "+row["filename"])
        revisions[i]=tuple(torch.from_numpy(t) for t in planes)
        hashes[row["filename"]]=hashlib.sha256(b"".join(t.tobytes() for t in planes)).hexdigest()
        audit.append(dict(filename=row["filename"],exam=row["exam_id"],**stats))
    if not any(r["soft_foreground"] for r in audit):
        raise ValueError("No recoverable dual-reader disagreements")
    print("A3 paired:",sum(r["paired"] for r in audit),"of",len(audit),
          "| A1 fallback:",sum(not r["paired"] for r in audit),
          "| soft pixels:",sum(r["soft_foreground"] for r in audit),flush=True)
    meta=dict(arm=arm,seed=seed,width=width,expert_width=width//2,perception=True,
        perception_channels=channels,channel_names=list(CHANNELS[:channels]),epochs=epochs,
        a3_hashes=hashes,base_sha256=d.digest(best),folds_sha256=d.digest(SOURCE/"folds.csv"),
        guide_sha256=d.digest(gd/"guides.npz"),test_access=False,batch=1,
        selection="A1 native full-image mean foreground IoU",precision="fp32",
        perception_input="legacy CLAHE channel",lr=.0003,
        reader_hashes=reader_hashes, selection_includes_epoch_zero=True,
        code_sha256={n:d.digest(Path(__file__).with_name(n)) for n in ("g8_train.py","g8_supervision.py","g7_wide_model.py","g7_perception_extended.py","g7_perception_cuda.py","a3_consensus.py","human_consensus.py","scale_experts.py","cooperative_moe.py")},
        a3_version=VERSION, a3_audit=audit, disagreement_weight=DISAGREEMENT_WEIGHT,
        cortex_weight=cortex_weight, unknown_weight=0.,
        loss="confidence-weighted soft Dice + 0.1 confidence-weighted expert Dice/BCE + 0.01 correction L1",
        perception_backend="torch_device_extended_v1")
    protocol=out/"protocol.json"
    resume=out/"resume.pth"
    summary=out/"summary.json"
    if out.exists():
        if not protocol.is_file():
            raise ValueError("Existing run has no protocol: "+str(out))
        stored=json.loads(protocol.read_text())
        if stored!=meta:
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
    o.write_csv(out/"a3_audit.csv",audit)
    o.set_seed(seed)
    base=GuidedFamily(FamilyF(8),"G3b",.5)
    base.load_state_dict(torch.load(best,map_location="cpu",weights_only=True))
    net=G7WideFamily(base,width,channels).cuda()
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    total_params=sum(p.numel() for p in net.parameters())
    print(f"Perception={channels} width={width} expert_width={width//2} trainable={params:,} total={total_params:,}",flush=True)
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
                a_native,b_native,w_native=revisions[i]
                a=human.pack([a_native],y.shape,False,x.device).long()
                b=human.pack([b_native],y.shape,False,x.device).long()
                confidence=torch.zeros(y.shape,device=x.device,dtype=torch.float32)
                hh,ww=w_native.shape
                confidence[0,:hh,:ww]=w_native.to(x.device)
                g=pack_guides([guides[i]],x.shape[-2:],x.device)
                opt.zero_grad(set_to_none=True)
                z,aux=net(x,[tuple(inputs[i].shape[1:])],guide=g,return_aux=True)
                seg,expert=weighted_losses(z,aux,a,b,confidence,valid,cortex_weight)
                loss=seg+.1*expert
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
        trainable_parameters=params,total_parameters=total_params,
        peak_mib=max(row["peak_mib"] for row in history),
        sha256=d.digest(out/"best_adapter.pth")))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=tuple(ARMS),default="G8a")
    p.add_argument("--seed",type=int,choices=(42,123,2026),default=42)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--all-seeds",action="store_true")
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    from .g7_export import export_results
    seeds=(42,123,2026) if a.all_seeds else (a.seed,)
    for seed in seeds:
        run(a.arm,seed,a.epochs,a.root)
    export_results(a.root,a.arm,seeds)

if __name__=="__main__":
    main()
