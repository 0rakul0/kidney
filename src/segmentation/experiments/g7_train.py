"""G7 pilot on frozen G3b, fixed development split; no test access."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from . import distill_native_inner as d, human_consensus as human
from .anatomical_fusion import GuidedFamily, pack_guides
from .family_f import FamilyF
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
    if out.exists():
        raise FileExistsError(f"Preserve existing run: {out}")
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
    out.mkdir(parents=True,exist_ok=False)
    extra,paired=human.prepare(cases,out)
    meta=dict(arm=arm,seed=seed,width=width,perception=perception,epochs=epochs,
        a3_hashes=hashes,base_sha256=d.digest(best),folds_sha256=d.digest(SOURCE/"folds.csv"),
        guide_sha256=d.digest(gd/"guides.npz"),test_access=False,batch=1,
        selection="A1 native full-image mean foreground IoU",precision="fp32",
        perception_input="legacy CLAHE channel",lr=.0003)
    (out/"protocol.json").write_text(json.dumps(meta,indent=2))
    o.set_seed(seed)
    base=GuidedFamily(FamilyF(8),"G3b",.5)
    base.load_state_dict(torch.load(best,map_location="cpu",weights_only=True))
    net=G7Family(base,width,perception).cuda()
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.0003)
    rng=torch.Generator().manual_seed(seed)
    history=[]
    best_score=-1.
    for epoch in range(epochs+1):
        if epoch:
            net.train()
            for j in torch.randperm(len(train),generator=rng).tolist():
                i=train[j]
                x,y,valid=o.collate([inputs[i]])
                b=human.pack([extra[i]],y.shape,False,x.device)
                if i in revisions:
                    y=human.pack([revisions[i]],y.shape,False,x.device).long()
                    b=y
                g=pack_guides([guides[i]],x.shape[-2:],x.device)
                opt.zero_grad(set_to_none=True)
                z=net(x,[tuple(inputs[i].shape[1:])],guide=g)
                loss=human.human_dice(z,y,b,valid,"soft")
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
                truth=cases[i][3]
                row=dict(filename=cases[i][0]["filename"],exam=cases[i][0]["exam_id"])
                for c,label in enumerate(("cortex","medulla","cec"),1):
                    p,t=pred==c,truth==c
                    row[label+"_iou"]=float((p&t).sum()/max(1,(p|t).sum()))
                    row[label+"_dice"]=float(2*(p&t).sum()/max(1,p.sum()+t.sum()))
                row["mean_foreground_iou"]=float(np.mean([row[k+"_iou"] for k in ("cortex","medulla","cec")]))
                rows.append(row)
        score=float(np.mean([r["mean_foreground_iou"] for r in rows]))
        o.write_csv(out/f"val_{epoch}.csv",rows)
        history.append(dict(epoch=epoch,mean_foreground_iou=score))
        o.write_csv(out/"history.csv",history)
        print(arm,seed,epoch,score,flush=True)
        if epoch and score>best_score:
            best_score=score
            selected=epoch
            torch.save({k:v for k,v in net.state_dict().items() if not k.startswith("base.")},out/"best_adapter.pth")
    (out/"summary.json").write_text(json.dumps(dict(epoch=selected,mean_foreground_iou=best_score,
        sha256=d.digest(out/"best_adapter.pth")),indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=tuple(ARMS),default="G7a")
    p.add_argument("--seed",type=int,choices=(42,123,2026),default=42)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--a3-root",type=Path,default=A3_ROOT)
    a=p.parse_args()
    run(a.arm,a.seed,a.epochs,a.root,a.a3_root)

if __name__=="__main__":
    main()
