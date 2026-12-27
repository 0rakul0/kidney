"""G9a coverage and G9b anatomical complement diagnostics; no fitting or test access."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import torch
from . import distill_native_inner as d
from .g5_g6_experiments import readers_for
from .g6f_topology import metric_rows
from .g8_adaptive_model import G8AdaptiveFamily
from .anatomical_fusion import GuidedFamily,pack_guides,geometry
from .family_f import FamilyF
from .g1b_multiatlas import library_for
from . import anatomical_multiatlas as ma
from .a3_consensus import converge
from .g9_geometry import MARGINS,expanded_support,overlap_counts,complement,independent_complement,conservative_cortex,capsule_audit

SOURCE=Path("results/native_capsule_04")
BASE=Path("results/family_g_03")
ADAPT=Path("results/family_g_17/adaptive")
ROOT=Path("results/family_g_18")
SEEDS=(42,123,2026)

def detail(pred,y,cap):
    # Unknown internal annotation pixels are excluded from these binary scores.
    valid=(y>0)|~np.asarray(cap,bool)
    c=overlap_counts(pred==1,y==1,valid)
    p=overlap_counts(np.isin(pred,(1,2)),np.isin(y,(1,2)),valid)
    return {**{"cortex_"+k:v for k,v in c.items()},
            **{"parenchyma_"+k:v for k,v in p.items()},
            "unknown_pred_cortex":int(((pred==1)&~valid).sum()),
            "unknown_pred_parenchyma":int((np.isin(pred,(1,2))&~valid).sum())}

def references(ref):
    a,ca,b,cb,paired=ref
    yield "A1",a,np.asarray(ca,bool)
    if paired:
        yield "A2",b,np.asarray(cb,bool)

def evaluation_refs(ref):
    yield from references(ref)
    a,ca,b,cb,_=ref
    y,candidate,_,paired=converge(a,ca,b,cb)
    if paired:
        # Only agreed tissues and known background. Disagreement is unknown.
        yield "A3_agreement",y,candidate

def audit(cases,refs,out):
    coverage=[];annotations=[];a3=[]
    for i,(row,img,k,_,crop) in enumerate(cases):
        ref=refs[i]
        identity=dict(filename=row["filename"],exam=row["exam_id"],split=row["split"])
        for margin in MARGINS:
            support,radius=expanded_support(k,margin)
            for name,y,cap in references(ref):
                coverage.append(dict(**identity,reference=name,margin_pct=margin,radius_px=radius,
                    **capsule_audit(k,support,y,cap)))
        for name,y,cap in references(ref):
            residual=complement(cap,y==2,y==3)
            gap=cap&(y==0)
            # Same-reader score is a decomposition audit, NOT independent accuracy.
            for target,t,tc in references(ref):
                annotations.append(dict(**identity,source_reader=name,reference=target,
                    same_reader=int(name==target),unlabeled_inside=int(gap.sum()),
                    source_capsule_pixels=int(cap.sum()),
                    residual_from_unlabeled=int(((residual==1)&gap).sum()),
                    raw_residual_cortex_dice=overlap_counts(residual==1,t==1)["dice"],
                    **detail(residual,t,tc)))
        a,ca,b,cb,_=ref
        y,candidate,disputed,paired=converge(a,ca,b,cb)
        if paired:
            common=np.asarray(ca,bool)&np.asarray(cb,bool)
            known=(y>0)&common
            residual=complement(common,y==2,y==3)
            a3.append(dict(**identity,common_capsule_pixels=int(common.sum()),
                agreed_cortex=int((y==1).sum()),agreed_medulla=int((y==2).sum()),
                agreed_cec=int((y==3).sum()),unknown_inside=int((common&~known).sum()),
                naive_residual_unknown=int(((residual==1)&~known).sum()),
                disputed_pixels=int(disputed.sum())))
    o=d.oof
    o.write_csv(out/"coverage.csv",coverage)
    o.write_csv(out/"annotation_complement.csv",annotations)
    o.write_csv(out/"a3_complement.csv",a3)

@torch.inference_mode()
def predict(cases,inputs,refs,train,val,out,adapt,seeds,margins):
    o=d.oof
    gd=BASE/"guides_k3_deform"
    gp=json.loads((gd/"protocol.json").read_text())
    if gp["protocol"]["source_sha256"]!=d.digest(SOURCE/"folds.csv") or gp["protocol"].get("train_only") is not True or d.digest(gd/"guides.npz")!=gp["sha256"]["guides.npz"]:
        raise ValueError("Guide provenance mismatch")
    with np.load(gd/"guides.npz",allow_pickle=False) as f:
        guides={i:f[str(i)] for i in val}
    library,manifest=library_for(cases,train)
    train_exams={cases[i][0]["exam_id"] for i in train}
    queries={};donors=[]
    for i in val:
        row,img,k,a,crop=cases[i]
        for margin in margins:
            if margin==0:
                queries[i,margin]=(cases[i],inputs[i],guides[i])
                continue
            support,radius=expanded_support(k,margin)
            crop,_=o.dimensions(support)
            case=(row,img,support,a,crop)
            item=o.preprocess(case,side=0)
            g,selected=ma.project(img[crop],support[crop],library,k=3,exclude_exam=row["exam_id"],deformable=True)
            for donor in selected:
                if donor["donor_exam"] not in train_exams or donor["donor_exam"]==row["exam_id"]:
                    raise ValueError("Donor leakage")
                donors.append(dict(filename=row["filename"],exam=row["exam_id"],margin_pct=margin,**donor))
            queries[i,margin]=(case,item,np.concatenate((g,geometry(support[crop])),axis=0))
    o.write_csv(out/"library.csv",manifest)
    if donors:
        o.write_csv(out/"donors.csv",donors)
    rows=[];details=[];hashes={}
    for seed in seeds:
        best=BASE/f"G3b_F8_k3_deform_a0.5_s{seed}"/"best.pth"
        folder=adapt/f"G8c1_s{seed}"
        protocol=json.loads((folder/"protocol.json").read_text())
        summary=json.loads((folder/"summary.json").read_text())
        ck=folder/"best_adapter.pth"
        if (protocol["arm"]!="G8c1" or protocol["seed"]!=seed or protocol["base_sha256"]!=d.digest(best)
            or protocol["folds_sha256"]!=d.digest(SOURCE/"folds.csv") or protocol["guide_sha256"]!=d.digest(gd/"guides.npz")
            or protocol.get("test_access") is not False or summary["sha256"]!=d.digest(ck)):
            raise ValueError("Checkpoint provenance mismatch")
        archived={r["filename"]:float(r["mean_foreground_iou"]) for r in o.read_csv(folder/f"val_{summary['epoch']}.csv") if r["reference"]=="A1_50"}
        if set(archived)!={cases[i][0]["filename"] for i in val}:
            raise ValueError("Archived validation cohort mismatch")
        base=GuidedFamily(FamilyF(8),"G3b",.5)
        base.load_state_dict(torch.load(best,map_location="cpu",weights_only=True))
        net=G8AdaptiveFamily(base,"G8c1")
        net.restore_trainable(torch.load(ck,map_location="cpu",weights_only=True))
        net.cuda().eval()
        hashes[str(seed)]=dict(base=d.digest(best),adapter=d.digest(ck),epoch=summary["epoch"])
        for i in val:
            for margin in margins:
                case,item,g=queries[i,margin]
                row,_,k,_,crop=case
                x,_,_=o.collate([item])
                h,w=item.shape[1:]
                z,aux=net(x,[(h,w)],guide=pack_guides([g],x.shape[-2:],x.device),return_aux=True)
                direct=d.full_labels(z[0,:,:h,:w].softmax(0).cpu(),case)
                p=np.zeros((4,*k.shape),np.float32)
                p[(slice(None),*crop)]=aux["binary"][0,:,:h,:w].sigmoid().cpu().numpy()
                residual=complement(k,direct==2,direct==3)
                independent=independent_complement(k,p)
                selective=conservative_cortex(k,direct,independent,p)
                # Selective cortex is not a complete segmentation; score separately.
                models={"direct":direct,"residual_argmax":residual,"residual_aux":independent}
                for name,pred in models.items():
                    entries=metric_rows(pred,case,refs[i],name,seed)
                    if margin==0 and name=="direct" and not np.isclose(entries[0]["mean_foreground_iou"],archived[row["filename"]],rtol=0,atol=1e-8):
                        raise ValueError("Baseline replay differs: "+row["filename"])
                    rows.extend(dict(r,margin_pct=margin) for r in entries)
                    for ref,y,cap in evaluation_refs(refs[i]):
                        details.append(dict(model=name,seed=seed,filename=row["filename"],exam=row["exam_id"],
                            reference=ref,margin_pct=margin,selective=0,
                            aux_medulla_cec_overlap=int((k&(p[1]>=.5)&(p[2]>=.5)).sum()),
                            **detail(pred,y,cap)))
                for ref,y,cap in evaluation_refs(refs[i]):
                    valid=(y>0)|~cap
                    counts=overlap_counts(selective,y==1,valid)
                    # Same schema as detail; parenchyma not estimated by selective cortex.
                    details.append(dict(model="selective_cortex",seed=seed,filename=row["filename"],exam=row["exam_id"],
                        reference=ref,margin_pct=margin,selective=1,
                        aux_medulla_cec_overlap=int((k&(p[1]>=.5)&(p[2]>=.5)).sum()),
                        **{"cortex_"+key:v for key,v in counts.items()},
                        **{"parenchyma_"+key:None for key in counts},
                        unknown_pred_cortex=int((selective&~valid).sum()),unknown_pred_parenchyma=None))
        del net,base
        torch.cuda.empty_cache()
        print("G9b seed",seed,flush=True)
    o.write_csv(out/"prediction_metrics.csv",rows)
    o.write_csv(out/"prediction_details.csv",details)
    return hashes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("G9a","G9b","both"),default="both")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--adaptive",type=Path,default=ADAPT)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--original-only",action="store_true",help="G9b only at margin zero")
    args=p.parse_args()
    if args.arm!="G9a" and not torch.cuda.is_available():
        raise RuntimeError("G9b requires CUDA")
    cases,inputs,_=d.read_native(SOURCE,check_student=False)
    train=[i for i,c in enumerate(cases) if c[0]["split"]=="train"]
    val=[i for i,c in enumerate(cases) if c[0]["split"]=="val"]
    if len(train)!=234 or len(val)!=50 or len(cases)!=284 or {cases[i][0]["exam_id"] for i in train}&{cases[i][0]["exam_id"] for i in val}:
        raise ValueError("Invalid development split")
    refs,reader_hashes=readers_for(cases)
    out=args.root/args.arm
    out.mkdir(parents=True,exist_ok=False)
    audit(cases,refs,out)
    seeds=SEEDS if args.seed is None else (args.seed,)
    margins=(0,) if args.original_only else MARGINS
    hashes=predict(cases,inputs,refs,train,val,out,args.adaptive,seeds,margins) if args.arm!="G9a" else {}
    (out/"protocol.json").write_text(json.dumps(dict(arm=args.arm,test_access=False,diagnostic_only=True,
        margins=list(MARGINS),prediction_margins=list(margins) if hashes else [],
        margin_definition="ceil(percent * shorter axis of predicted capsule bounding box / 100), Euclidean dilation",
        auxiliary_threshold=.5,overlap_priority="CEC > medulla > cortex",checkpoints=hashes,
        folds_sha256=d.digest(SOURCE/"folds.csv"),reader_hashes=reader_hashes,
        code_sha256={name:d.digest(Path(__file__).with_name(name)) for name in ("g9_diagnostics.py","g9_geometry.py","g8_adaptive_model.py")}),indent=2))
    target=out/f"{args.arm}_resultados.zip"
    with ZipFile(target,"w",ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in (".csv",".json"):
                z.write(f,f.name)
    print("Results:",target,flush=True)

if __name__=="__main__":
    main()
