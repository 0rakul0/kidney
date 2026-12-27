"""G8-O: inference-only oracle; never use validation masks to build the atlas library."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from . import distill_native_inner as d
from .g5_g6_experiments import readers_for
from .g6f_topology import metric_rows
from .g1b_multiatlas import library_for
from . import anatomical_multiatlas as ma
from .anatomical_fusion import GuidedFamily,pack_guides,geometry
from .family_f import FamilyF
from .g8_adaptive_model import G8AdaptiveFamily

SOURCE=Path("results/native_capsule_04")
BASE=Path("results/family_g_03")
ADAPT=Path("results/family_g_17/adaptive")
ROOT=Path("results/family_g_17/oracle")

def coverage(k,y):
    k=np.asarray(k,bool)
    return {f"class_{c}_recall_ceiling":float(((y==c)&k).sum()/max(1,(y==c).sum()))
            for c in (1,2,3)}

@torch.inference_mode()
def run(root,adapt,seeds):
    o=d.oof
    cases,inputs,_=d.read_native(SOURCE,check_student=False)
    train=[i for i,c in enumerate(cases) if c[0]["split"]=="train"]
    val=[i for i,c in enumerate(cases) if c[0]["split"]=="val"]
    if len(train)!=234 or len(val)!=50 or {cases[i][0]["exam_id"] for i in train}&{cases[i][0]["exam_id"] for i in val}:
        raise ValueError("Unexpected split or leakage")
    refs,_=readers_for(cases)
    library,manifest=library_for(cases,train)
    gd=BASE/"guides_k3_deform"
    gp=json.loads((gd/"protocol.json").read_text())
    if gp["protocol"]["source_sha256"]!=d.digest(SOURCE/"folds.csv") or gp["protocol"].get("train_only") is not True or d.digest(gd/"guides.npz")!=gp["sha256"]["guides.npz"]:
        raise ValueError("Guide provenance mismatch")
    with np.load(gd/"guides.npz",allow_pickle=False) as f:
        guides={i:f[str(i)] for i in val}
    # Prepare manual-capsule queries exactly once, using training-only donors.
    oracle={}
    coverage_rows=[]
    donors=[]
    train_exams={cases[i][0]["exam_id"] for i in train}
    for i in val:
        row,img,k,a,_=cases[i]
        _,ca,b,cb,paired=refs[i]
        ca=ca.astype(bool)
        if not ca.any():
            raise ValueError("Empty A1 oracle capsule")
        crop,_=o.dimensions(ca)
        case=(row,img,ca,a,crop)
        item=o.preprocess(case,side=0)
        g,selected=ma.project(img[crop],ca[crop],library,k=3,exclude_exam=row["exam_id"],deformable=True)
        for donor in selected:
            if donor["donor_exam"] not in train_exams or donor["donor_exam"]==row["exam_id"]:
                raise ValueError("Oracle donor leakage")
            donors.append(dict(filename=row["filename"],exam=row["exam_id"],**donor))
        oracle[i]=(case,item,np.concatenate((g,geometry(ca[crop])),axis=0))
        for ref,y,cap in [("A1_50",a,ca)]+([("A2_49",b,cb)] if paired else []):
            for name,mask in [("predicted_capsule",k),("manual_A1_capsule",ca)]:
                cap=np.asarray(cap,dtype=bool)
                union=(mask|cap).sum()
                coverage_rows.append(dict(filename=row["filename"],exam=row["exam_id"],reference=ref,
                    capsule=name,capsule_iou=float((mask&cap).sum()/max(1,union)),**coverage(mask,y)))
    root.mkdir(parents=True,exist_ok=False)
    o.write_csv(root/"coverage.csv",coverage_rows)
    o.write_csv(root/"library.csv",manifest)
    o.write_csv(root/"donors.csv",donors)
    rows=[]; hashes={}
    for seed in seeds:
        folder=BASE/f"G3b_F8_k3_deform_a0.5_s{seed}"
        best=folder/"best.pth"
        run=adapt/f"G8c1_s{seed}"
        protocol=json.loads((run/"protocol.json").read_text())
        summary=json.loads((run/"summary.json").read_text())
        ck=run/"best_adapter.pth"
        if (protocol["arm"]!="G8c1" or protocol["seed"]!=seed or protocol["base_sha256"]!=d.digest(best)
            or protocol["folds_sha256"]!=d.digest(SOURCE/"folds.csv") or protocol["guide_sha256"]!=d.digest(gd/"guides.npz")
            or protocol.get("test_access") is not False or summary["sha256"]!=d.digest(ck)):
            raise ValueError("Oracle checkpoint provenance mismatch")
        archived={r["filename"]:float(r["mean_foreground_iou"]) for r in o.read_csv(run/f"val_{summary['epoch']}.csv") if r["reference"]=="A1_50"}
        if set(archived)!={cases[i][0]["filename"] for i in val}:
            raise ValueError("Archived validation cohort mismatch")
        base=GuidedFamily(FamilyF(8),"G3b",.5)
        base.load_state_dict(torch.load(best,map_location="cpu",weights_only=True))
        net=G8AdaptiveFamily(base,"G8c1")
        net.restore_trainable(torch.load(ck,map_location="cpu",weights_only=True))
        net.cuda().eval()
        hashes[str(seed)]=dict(base=d.digest(best),adapter=d.digest(ck))
        for i in val:
            for name,case,item,g in [("predicted_capsule",cases[i],inputs[i],guides[i]),
                                     ("manual_A1_capsule",*oracle[i])]:
                x,_,_=o.collate([item])
                h,w=item.shape[1:]
                z=net(x,[(h,w)],guide=pack_guides([g],x.shape[-2:],x.device))
                pred=d.full_labels(z[0,:,:h,:w].softmax(0).cpu(),case)
                entries=metric_rows(pred,case,refs[i],name,seed)
                if name=="predicted_capsule" and not np.isclose(entries[0]["mean_foreground_iou"],archived[case[0]["filename"]],rtol=0,atol=1e-8):
                    raise ValueError("Reloaded baseline differs: "+case[0]["filename"])
                rows.extend(entries)
        del net,base
        torch.cuda.empty_cache()
        print("Oracle seed",seed,flush=True)
    o.write_csv(root/"metrics.csv",rows)
    (root/"protocol.json").write_text(json.dumps(dict(test_access=False,diagnostic_only=True,
        query_capsule="A1 manual; changes crop, preprocessing, registration and output support",
        seeds=list(seeds),checkpoints=hashes,folds_sha256=d.digest(SOURCE/"folds.csv"),
        donor_source="training only, original dual-reader library",code_sha256=d.digest(Path(__file__))),indent=2))
    from zipfile import ZipFile,ZIP_DEFLATED
    with ZipFile(root/"G8O_resultados.zip","w",ZIP_DEFLATED) as z:
        for name in ("coverage.csv","library.csv","donors.csv","metrics.csv","protocol.json"):
            z.write(root/name,name)
    print("Results:",root/"G8O_resultados.zip",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--adaptive",type=Path,default=ADAPT)
    p.add_argument("--seed",type=int,choices=(42,123,2026))
    a=p.parse_args()
    run(a.root,a.adaptive,(42,123,2026) if a.seed is None else (a.seed,))

if __name__=="__main__":
    main()
