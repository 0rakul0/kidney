"""G8d/e: isolate agreement atlas and cooperative spatial refinement against G8c1."""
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
from .g8_adaptive_model import G8AdaptiveFamily, ARMS as ADAPTIVE_ARMS, ADAPTER_LR, BACKBONE_LR
from .g8_spatial_model import G8SpatialFamily, GRIDS
from . import g8_atlas_a3
from .g7_perception_extended import CHANNELS
from .g8_supervision import targets, weighted_losses, VERSION, DISAGREEMENT_WEIGHT

SOURCE=Path("results/native_capsule_04")
BASE=Path("results/family_g_03")
ROOT=Path("results/family_g_17/atlas_spatial")
ATLAS=Path("results/family_g_17/atlas_a3")
ARMS=("G8d",*GRIDS)

def run(arm,seed,epochs,root):
    o=d.oof
    width,channels=64,16
    cortex_weight=2.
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
    if arm=="G8d":
        _,gd=g8_atlas_a3.prepare_guides(ATLAS,cases,inputs)
    else:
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
        perception_input="legacy CLAHE channel",lr=ADAPTER_LR,backbone_lr=BACKBONE_LR,
        unfrozen_modules=list(ADAPTIVE_ARMS["G8c1"]),backbone_mode="eval_with_grad",
        atlas_reference="A3_strict_agreement_paired_only" if arm=="G8d" else "original_dual_reader",
        atlas_protocol_sha256=d.digest(gd/"protocol.json"),refinement_stride=GRIDS.get(arm),
        checkpoint_format="adapter_plus_trainable_base_v1",
        reader_hashes=reader_hashes, selection_includes_epoch_zero=True,
        code_sha256={n:d.digest(Path(__file__).with_name(n)) for n in ("g8de_train.py","g8_atlas_a3.py","g8_spatial_model.py","anatomical_multiatlas.py","anatomical_atlas.py","g8_adaptive_model.py","g8_supervision.py","g7_wide_model.py","g7_perception_extended.py","g7_perception_cuda.py","a3_consensus.py","human_consensus.py","scale_experts.py","cooperative_moe.py","anatomical_fusion.py","family_hybrid.py","family_f.py","anatomical_router.py")},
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
    if arm=="G8d":
        from shutil import copyfile
        for name in ("library.csv","donors.csv","registration.csv","protocol.json"):
            copyfile(gd/name,out/("atlas_"+name))
    o.set_seed(seed)
    base=GuidedFamily(FamilyF(8),"G3b",.5)
    base.load_state_dict(torch.load(best,map_location="cpu",weights_only=True))
    net=(G8AdaptiveFamily(base,"G8c1") if arm=="G8d" else G8SpatialFamily(base,arm)).cuda()
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    total_params=sum(p.numel() for p in net.parameters())
    print(f"Perception={channels} width={width} expert_width={width//2} trainable={params:,} total={total_params:,}",flush=True)
    print("Device:",torch.cuda.get_device_name(),"perception:",meta["perception_backend"],flush=True)
    groups=net.optimizer_groups()
    group_counts={g["name"]:sum(p.numel() for p in g["params"]) for g in groups}
    print("Trainable groups:",group_counts,flush=True)
    opt=torch.optim.AdamW(groups,lr=ADAPTER_LR)
    initial=net.trainable_state()
    def adapter_state():
        return net.trainable_state()
    def restore_adapter(state):
        net.restore_trainable(state)
    def gradient_audit():
        result={}
        for g in groups:
            grads=[p.grad for p in g["params"] if p.grad is not None]
            if not grads or any(not torch.isfinite(v).all() for v in grads):
                raise ValueError("Missing or nonfinite gradients: "+g["name"])
            norm=float(torch.stack([v.detach().float().norm() for v in grads]).norm().item())
            if norm<=0:
                raise ValueError("Zero gradient in selected group: "+g["name"])
            result["grad_"+g["name"]]=norm
        if any(p.grad is not None for p in net.parameters() if not p.requires_grad):
            raise ValueError("Unexpected frozen parameter gradient")
        return result
    def update_audit():
        current=net.trainable_state()
        return {"update_"+g: float(sum((v.float()-initial[k].float()).square().sum().item()
            for k,v in current.items() if (k.startswith("base.base.encoder."+g+".") if g!="adapter" else not k.startswith("base.")))**.5)
            for g in group_counts}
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
        grad_stats={"grad_"+g:0. for g in group_counts}
        if epoch:
            net.train()
            rng=torch.Generator().manual_seed(seed+1000*epoch)
            order=torch.randperm(len(train),generator=rng).tolist()
            for j in order:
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
                if j==order[0]:
                    grad_stats=gradient_audit()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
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
            seconds=time.perf_counter()-tick,peak_mib=torch.cuda.max_memory_allocated()/2**20,
            reserved_mib=torch.cuda.max_memory_reserved()/2**20,**grad_stats,**update_audit()))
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
        trainable_parameters=params,total_parameters=total_params,trainable_groups=group_counts,
        checkpoint_format=meta["checkpoint_format"],refinement_stride=GRIDS.get(arm),
        selected_update_norms={k:v for k,v in history[selected].items() if k.startswith("update_")},
        peak_mib=max(row["peak_mib"] for row in history),
        sha256=d.digest(out/"best_adapter.pth")))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=tuple(ARMS),default="G8d")
    p.add_argument("--seed",type=int,choices=(42,123,2026),default=42)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--all-seeds",action="store_true")
    p.add_argument("--all-arms",action="store_true",help="Run atlas experiment and all four spatial ablations")
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    from .g7_export import export_results
    seeds=(42,123,2026) if a.all_seeds else (a.seed,)
    for arm in (tuple(ARMS) if a.all_arms else (a.arm,)):
        for seed in seeds:
            run(arm,seed,a.epochs,a.root)
        export_results(a.root,arm,seeds)

if __name__=="__main__":
    main()
