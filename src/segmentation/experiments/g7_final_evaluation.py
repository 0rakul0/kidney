"""G7 locked held-out evaluation: freeze -> infer without labels -> score once."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import g7_metrics as m
from . import g5_g6_experiments as old
from . import anatomical_multiatlas as ma
from . import multiatlas_guides as maps
from .anatomical_fusion import GuidedFamily, geometry, pack_guides
from .family_f import FamilyF
from .g1b_multiatlas import library_for
from .g1_g2_atlas import SOURCE, SEEDS, load_cases
from .native_capsule import Capsule
from .recover_native_capsule import predict, quality, decide, component
from .guard_native_capsule import guard

ROOT=Path("results/family_g_06/G7")
BASE=Path("results/family_g_03")
MODELS=("F5","F8","G3b-F8")
d,o=old.d,old.o
HERE=Path(__file__).parent
CODES=("g7_final_evaluation.py","g7_metrics.py","native_capsule.py",
       "recover_native_capsule.py","guard_native_capsule.py","crossfit_capsule.py",
       "train_oof_resolutions.py","review_cortex_oof.py","refine_inner_iou.py",
       "train_inner_deeplab.py","evaluate_distilled_pipeline.py","distill_native_inner.py",
       "family_f.py","family_hybrid.py","scale_experts.py","anatomical_fusion.py",
       "anatomical_router.py","anatomical_multiatlas.py","anatomical_atlas.py",
       "g1b_multiatlas.py","multiatlas_guides.py","g1_g2_atlas.py","g5_g6_experiments.py")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path,rows,fields=None):
    if fields is None:
        fields=list(rows[0])
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(path,sha):
    if m.digest(path)!=sha:
        raise ValueError("Artifact changed: "+str(path))


def folder(model,seed):
    if model=="F5":
        return Path("results/f11_f14_01")/f"F5_s{seed}"
    if model=="F8":
        return Path("results/f7_f10_01")/f"F8_s{seed}"
    if model=="G3b-F8":
        return BASE/f"G3b_F8_k3_deform_a0.5_s{seed}"
    raise ValueError(model)


def freeze_protocol():
    # Metadata and checkpoints only: no test image or annotation pixels.
    o.audit()
    manifest=o.ROOT/"manifest.csv"
    folds=SOURCE/"folds.csv"
    source=load(SOURCE/"protocol.json")
    verify(manifest,source["sha256"]["manifest.csv"])
    verify(folds,source["sha256"]["folds.csv"])
    rows=read(manifest)
    test=m.validate_partition(rows,read(folds))
    artifacts={str(p):m.digest(p) for p in (manifest,folds,SOURCE/"protocol.json",SOURCE/"sizes.csv")}
    for f in range(3):
        weight=SOURCE/f"fold_{f}.pth"
        raw=Path("results/native_capsule_01")/weight.name
        sha=m.digest(weight)
        verify(raw,sha)
        artifacts[str(weight)]=sha
    atlas=BASE/"guides_k3_deform"
    atlas_protocol=load(atlas/"protocol.json")
    p=atlas_protocol["protocol"]
    if p["k"]!=3 or not p["deformable"] or not p["train_only"] or p["test_access"]:
        raise ValueError("Unexpected frozen atlas")
    verify(folds,p["source_sha256"])
    artifacts[str(atlas/"protocol.json")]=m.digest(atlas/"protocol.json")
    for name,sha in atlas_protocol["sha256"].items():
        if name not in ("library.csv","donors.csv","registration.csv","guides.npz"):
            raise ValueError("Unexpected atlas artifact")
        verify(atlas/name,sha)
        artifacts[str(atlas/name)]=sha
    if set(atlas_protocol["sha256"])!={"library.csv","donors.csv","registration.csv","guides.npz"}:
        raise ValueError("Incomplete atlas")
    checkpoints=[]
    annotations=None
    for model in MODELS:
        arm=5 if model=="F5" else 8
        for seed in SEEDS:
            run=folder(model,seed)
            meta=load(run/"protocol.json")
            summary=load(run/"summary.json")
            if meta["arm"]!=arm or meta["seed"]!=seed or meta["resolution"]!="native" or meta["human"]!="soft" or meta.get("test_access",False):
                raise ValueError("Unexpected selected model "+str(run))
            verify(folds,meta["sha256"]["folds.csv"])
            verify(run/"annotations.csv",meta["sha256"]["annotations.csv"])
            if annotations is None:
                annotations=meta["sha256"]["annotations.csv"]
            if meta["sha256"]["annotations.csv"]!=annotations:
                raise ValueError("Unmatched annotations between selected runs")
            if model=="G3b-F8":
                if (meta["variant"]!="G3b" or meta["k"]!=3 or not meta["deformable"] or
                        meta["atlas_alpha"]!=.5 or meta["atlas_feature_fusion"]):
                    raise ValueError("Changed G3b configuration")
                verify(atlas/"guides.npz",meta["atlas_sha256"])
                verify(atlas/"protocol.json",meta["atlas_protocol_sha256"])
            verify(run/"best.pth",summary["sha256"])
            epoch=int(summary["epoch"])
            if not 1<=epoch<=30:
                raise ValueError("Unexpected selected epoch")
            paths=[run/"protocol.json",run/"summary.json",run/"annotations.csv",
                   run/f"val_{epoch}.csv",run/f"reader2_{epoch}.csv",run/f"soft_{epoch}.csv"]
            for path in paths:
                artifacts[str(path)]=m.digest(path)
            artifacts[str(run/"best.pth")]=summary["sha256"]
            checkpoints.append(dict(model=model,seed=seed,epoch=epoch,sha256=summary["sha256"],
                                    folder=str(run)))
    return dict(version=1,models=list(MODELS),seeds=list(SEEDS),selection="frozen validation checkpoints",
                primary="G3b-F8 vs F8, soft reader vote mean_foreground IoU",
                secondary="F5 comparison, per-region Dice/IoU/precision/recall/HD95; descriptive",
                bootstrap=10000,bootstrap_unit="exam",seed_aggregation="mean metrics, not ensemble",
                capsule="one existing fold per exam; sorted test exams shuffled seed 42, modulo 3; native recovery and guard",
                capsule_threshold=.4,atlas_k=3,atlas_alpha=.5,atlas_deformable=True,
                hd95="max directional p95 native pixels; soft reference averages reader-specific HD95",
                empty_prediction_hd95="undefined; report coverage; overlap failures retained",
                test_cases=test,checkpoints=checkpoints,sha256=artifacts,
                code_sha256={n:m.digest(HERE/n) for n in CODES},
                no_training=True,freeze_reads_test_pixels=False,
                prior_test_exposure="not independently audited outside this experimental protocol")


def require_frozen():
    path=ROOT/"frozen_protocol.json"
    if not path.exists():
        raise ValueError("Run --stage freeze first")
    protocol=load(path)
    if freeze_protocol()!=protocol:
        raise ValueError("Frozen protocol or artifacts changed; do not retune on test")
    return protocol


def freeze():
    protocol=freeze_protocol()
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/"frozen_protocol.json"
    if path.exists():
        if load(path)!=protocol:
            raise ValueError("Existing protocol differs; do not overwrite a frozen evaluation")
    else:
        old.atomic_json(path,protocol)
    print("G7 frozen:",path,"; test pixels not read",flush=True)


@torch.inference_mode()
def capsule_prediction(net,alt,state,img):
    x=torch.from_numpy(cv2.createCLAHE(2.,(8,8)).apply(img))[None,None].to(d.DEVICE).float()/255
    torch.cuda.synchronize()
    start=time.perf_counter()
    a,b=predict(net,x)
    original=component((a+b)/2)
    mask,q=quality(a,b)
    action="keep"
    s=None
    prob=(a+b)/2
    if q<.87 or mask.mean()<.01:
        # Same per-image BN fallback as native_capsule_03. Reset buffers before each image.
        alt.load_state_dict(state)
        u,v=predict(alt.train(),x)
        n,s=quality(u,v)
        action=decide(mask,q,n,s)
        if action=="replace":
            prob=(u+v)/2
        elif action=="blend":
            prob=(a+b+u+v)/4
    result=original if action=="keep" else component(prob)
    if guard(original,result):
        action="guard"
        result=original
    torch.cuda.synchronize()
    return result,dict(capsule_ms=1000*(time.perf_counter()-start),
                       confidence=q,alternative=s,action=action,pixels=int(result.sum()))


def save_mask(path,mask):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),mask.astype(np.uint8)):
        raise OSError("Cannot save mask "+str(path))


def model_for(model,seed):
    arm=5 if model=="F5" else 8
    net=FamilyF(arm)
    if model=="G3b-F8":
        net=GuidedFamily(net,"G3b",.5)
    net.load_state_dict(torch.load(folder(model,seed)/"best.pth",map_location="cpu",weights_only=True))
    return net.to(d.DEVICE).eval().requires_grad_(False)


@torch.inference_mode()
def inner_prediction(net,case,item,guide=None):
    x,_,_=o.collate([item])
    h,w=item.shape[1:]
    g=pack_guides([guide],x.shape[-2:],x.device) if guide is not None else None
    torch.cuda.synchronize()
    start=time.perf_counter()
    logits=net(x,[(h,w)],guide=g) if g is not None else net(x,[(h,w)])
    pred=d.full_labels(logits[0,:,:h,:w].softmax(0),case)
    torch.cuda.synchronize()
    return pred,1000*(time.perf_counter()-start)


def verify_validation(net,model,seed,cases,inputs,val,guides):
    run=folder(model,seed)
    epoch=load(run/"summary.json")["epoch"]
    expected={r["filename"]:r for r in read(run/f"val_{epoch}.csv")}
    if set(expected)!={cases[i][0]["filename"] for i in val}:
        raise ValueError("Validation manifest mismatch")
    for i in val:
        pred,_=inner_prediction(net,cases[i],inputs[i],guides[i] if model=="G3b-F8" else None)
        reference=cases[i][3]
        actual=o.pipe.metrics(pred,reference)
        for key in ("cortex_iou","medulla_iou","central_echo_complex_iou","mean_foreground_iou"):
            if not np.isclose(actual[key],float(expected[cases[i][0]["filename"]][key]),atol=1e-8,rtol=0):
                raise ValueError("Validation replay mismatch; stop before test inference: "+model+" "+str(seed))


def seal(folder,filename,protocol_path,extra=None):
    files={p.relative_to(folder).as_posix():m.digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    old.atomic_json(folder/filename,dict(protocol_sha256=m.digest(protocol_path),sha256=files,**(extra or {})))


def verify_seal(folder,filename):
    data=load(folder/filename)
    verify(ROOT/"frozen_protocol.json",data["protocol_sha256"])
    for name,sha in data["sha256"].items():
        p=Path(name)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("Invalid sealed path")
        verify(folder/p,sha)
    actual={p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p!=folder/filename}
    if actual!=set(data["sha256"]):
        raise ValueError("Unexpected files in sealed output")
    return data


def infer():
    protocol=require_frozen()
    out=ROOT/"predictions"
    if out.exists():
        verify_seal(out,"sealed.json")
        print("Existing sealed predictions verified; no new inference")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for matched inference")
    tmp=ROOT/"predictions.building"
    if tmp.exists():
        raise FileExistsError("Incomplete inference; rename predictions.building before restarting")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    o.set_seed(42)
    cases,inputs,_,train,val=load_cases()
    guides,guide_folder=maps.prepare_guides(BASE,cases,inputs,3,True)
    library,manifest=library_for(cases,train)
    if manifest!=load(guide_folder/"protocol.json")["protocol"]["library"]:
        raise ValueError("Atlas donor library changed")
    refs,hashes=old.readers_for(cases)
    archived={r["filename"]:r for r in read(folder("F5",42)/"annotations.csv")}
    if len(archived)!=len(hashes) or any(archived[r["filename"]][key]!=r[key]
                                       for r in hashes for key in ("sha256_a","sha256_b")):
        raise ValueError("Training/validation annotation provenance changed")
    # Replay every validation checkpoint before any test pixels are loaded.
    for model in MODELS:
        for seed in SEEDS:
            net=model_for(model,seed)
            verify_validation(net,model,seed,cases,inputs,val,guides)
            del net
            torch.cuda.empty_cache()
            print("Verified validation replay",model,seed,flush=True)
    train_exams={cases[i][0]["exam_id"] for i in train}
    seen={r["full_sha256"] for r in read(SOURCE/"folds.csv")}
    test=protocol["test_cases"]
    images={}
    image_rows=[]
    for row in test:
        img=o.pipe.read_gray(o.FULL/"images"/row["filename"])
        sha=old.bytes_hash(img)
        if sha in seen:
            raise ValueError("Test image duplicates a training/validation image")
        images[row["filename"]]=img
        image_rows.append(dict(**row,sha256=sha,height=img.shape[0],width=img.shape[1]))
    tmp.mkdir(exist_ok=False)
    write(tmp/"images.csv",image_rows)
    test_cases={}
    test_inputs={}
    test_guides={}
    prep={}
    donors=[]
    for fold in range(3):
        state=torch.load(SOURCE/f"fold_{fold}.pth",map_location="cpu",weights_only=True)
        net=Capsule()
        net.load_state_dict(state)
        net.to(d.DEVICE,memory_format=torch.channels_last).eval()
        alt=Capsule().to(d.DEVICE)
        for row in test:
            if row["fold"]!=fold:
                continue
            name=row["filename"]
            img=images[name]
            k,info=capsule_prediction(net,alt,state,img)
            save_mask(tmp/"capsule"/name,k.astype(np.uint8)*255)
            crop,_=o.dimensions(k)
            # Dummy labels are never read from disk and never passed to the network.
            case=(dict(**row,split="test"),img,k,np.zeros(img.shape,np.uint8),crop)
            t=time.perf_counter()
            item=o.preprocess(case,0)
            pre_ms=1000*(time.perf_counter()-t)
            t=time.perf_counter()
            guide,selected=ma.project(img[crop],k[crop],library,k=3,exclude_exam=row["exam_id"],deformable=True)
            guide=np.concatenate((guide,geometry(k[crop])),axis=0)
            atlas_ms=1000*(time.perf_counter()-t)
            if guide.shape!=(7,*item.shape[1:]) or not np.isfinite(guide).all():
                raise ValueError("Invalid guide")
            if any(s["donor_exam"] not in train_exams or s["donor_exam"]==row["exam_id"] for s in selected):
                raise ValueError("Donor leakage")
            if len({s["donor_exam"] for s in selected})!=len(selected):
                raise ValueError("Duplicate donor exam")
            donors.extend(dict(filename=name,exam_id=row["exam_id"],**s) for s in selected)
            prep[name]=dict(**row,**info,preprocess_ms=pre_ms,atlas_ms=atlas_ms,n_donors=len(selected))
            test_cases[name],test_inputs[name],test_guides[name]=case,item,guide
        del net,alt
        torch.cuda.empty_cache()
    write(tmp/"capsule.csv",[prep[row["filename"]] for row in test])
    write(tmp/"donors.csv",donors,fields=["filename","exam_id","donor","donor_exam","donor_fold","sign",
                    "similarity","visual","orientation_margin","dice_before","dice_after","deformed","weight"])
    times=[]
    for model in MODELS:
        for seed in SEEDS:
            net=model_for(model,seed)
            for row in test[:3]:
                name=row["filename"]
                inner_prediction(net,test_cases[name],test_inputs[name],test_guides[name] if model=="G3b-F8" else None)
            for row in test:
                name=row["filename"]
                pred,ms=inner_prediction(net,test_cases[name],test_inputs[name],test_guides[name] if model=="G3b-F8" else None)
                save_mask(tmp/model/f"s{seed}"/name,pred)
                p=prep[name]
                times.append(dict(model=model,seed=seed,**row,inner_ms=ms,
                                  total_measured_ms=ms+p["capsule_ms"]+p["preprocess_ms"]+
                                  (p["atlas_ms"] if model=="G3b-F8" else 0.)))
            del net
            torch.cuda.empty_cache()
            print("Predicted",model,seed,flush=True)
    write(tmp/"timing.csv",times)
    seal(tmp,"sealed.json",ROOT/"frozen_protocol.json",dict(test_images=51,models=9,test_labels_read=False,
                gpu=torch.cuda.get_device_name(),torch_version=str(torch.__version__)))
    tmp.rename(out)
    print("All predictions sealed. Run --stage score to open test annotations.",flush=True)


def report(rows,refs,out):
    summary,contrasts=[],[]
    idx={(r["model"],r["seed"],r["reference"],r["filename"]):r for r in rows}
    if len(idx)!=len(rows):
        raise ValueError("Duplicate metric key")
    for ref,names in refs.items():
        if not names:
            continue
        exams=[idx["F5",SEEDS[0],ref,f]["exam_id"] for f in names]
        for region in m.REGIONS:
            for metric in m.METRICS:
                key=region+"_"+metric
                arrays={}
                for model in MODELS:
                    values=np.array([[idx[model,s,ref,f][key] for f in names] for s in SEEDS],dtype=float)
                    arrays[model]=values
                    valid=np.isfinite(values).all(0)
                    avg=values[:,valid].mean(0)
                    groups=np.array(exams)[valid]
                    lo,hi=m.bootstrap(avg,groups) if len(avg) else (None,None)
                    summary.append(dict(model=model,reference=ref,region=region,metric=metric,
                           n_images=len(names),n_valid_all_seeds=int(valid.sum()),
                           n_exams_valid=len(set(groups)),n_missing_seed_images=int((~np.isfinite(values)).sum()),
                           mean=float(avg.mean()) if len(avg) else None,p025=lo,p975=hi,
                           seed_sd=float(values[:,valid].mean(1).std(ddof=1)) if len(avg) else None))
                for a,b in (("G3b-F8","F8"),("G3b-F8","F5"),("F8","F5")):
                    valid=np.isfinite(arrays[a]).all(0)&np.isfinite(arrays[b]).all(0)
                    delta=(arrays[a][:,valid]-arrays[b][:,valid]).mean(0)
                    groups=np.array(exams)[valid]
                    lo,hi=m.bootstrap(delta,groups) if len(delta) else (None,None)
                    contrasts.append(dict(model=a,control=b,reference=ref,region=region,metric=metric,
                        n_images=len(names),n_valid_all_seeds=int(valid.sum()),n_exams_valid=len(set(groups)),
                        delta=float(delta.mean()) if len(delta) else None,p025=lo,p975=hi,
                        primary=int(ref=="soft" and region=="mean_foreground" and metric=="iou" and a=="G3b-F8" and b=="F8")))
    write(out/"summary.csv",summary)
    write(out/"contrasts.csv",contrasts)
    return summary


def score():
    protocol=require_frozen()
    predroot=ROOT/"predictions"
    sealed=verify_seal(predroot,"sealed.json")
    if sealed["test_labels_read"] is not False or sealed["test_images"]!=51 or sealed["models"]!=9:
        raise ValueError("Predictions not sealed")
    out=ROOT/"report"
    if out.exists():
        verify_seal(out,"complete.json")
        verify(predroot/"sealed.json",load(out/"complete.json")["prediction_seal_sha256"])
        print("Existing test report verified; no new scoring")
        return
    tmp=ROOT/"report.building"
    if tmp.exists():
        raise FileExistsError("Incomplete scoring; preserve/rename report.building before restart")
    tmp.mkdir(exist_ok=False)
    rows,caps,agreement,audit=[],[],[],[]
    refs={"A1":[],"A2":[],"soft":[]}
    for row in protocol["test_cases"]:
        name=row["filename"]
        k=o.pipe.read_gray(predroot/"capsule"/name)>0
        a,ca,_=o.labels(name,1)
        if a.shape!=k.shape or ca.shape!=k.shape or not all(np.any(a==c) for c in (1,2,3)):
            raise ValueError("Incomplete A1 reference: "+name)
        try:
            b,cb,_=o.labels(name,2)
        except FileNotFoundError:
            b=cb=None
        if b is not None and (b.shape!=a.shape or cb.shape!=a.shape):
            raise ValueError("A2 geometry mismatch")
        paired=b is not None and all(np.any(b==c) for c in (1,2,3))
        audit.append(dict(**row,paired=int(paired),sha256_a=old.bytes_hash(a),sha256_ca=old.bytes_hash(ca),
                          sha256_b=old.bytes_hash(b) if b is not None else "",
                          sha256_cb=old.bytes_hash(cb) if cb is not None else ""))
        refs["A1"].append(name)
        if paired:
            refs["A2"].append(name)
            refs["soft"].append(name)
            agreement.append(dict(**row,**m.scores(a,b)))
        for ref,y,cap in [("A1",a,ca)]+([("A2",b,cb)] if paired else []):
            caps.append(dict(**row,reference=ref,**m.overlap(k,cap),hd95_px=m.hd95(k,cap),
                             missed_cortex=float(((y==1)&~k).sum()/(y==1).sum()),empty=int(not k.any())))
        for model in MODELS:
            for seed in SEEDS:
                p=o.pipe.read_gray(predroot/model/f"s{seed}"/name)
                if p.shape!=k.shape or not np.isin(p,[0,1,2,3]).all() or np.any(p[~k]):
                    raise ValueError("Invalid sealed mask")
                for ref,y,other in [("A1",a,None)]+([("A2",b,None),("soft",a,b)] if paired else []):
                    rows.append(dict(model=model,seed=seed,reference=ref,**row,**m.scores(p,y,other)))
    write(tmp/"annotations.csv",audit)
    write(tmp/"metrics.csv",rows)
    write(tmp/"capsule_metrics.csv",caps)
    if agreement:
        write(tmp/"human_agreement.csv",agreement)
    summary=report(rows,refs,tmp)
    timings=read(predroot/"timing.csv")
    performance=[]
    for model in MODELS:
        for seed in SEEDS:
            subset=[r for r in timings if r["model"]==model and int(r["seed"])==seed]
            if len(subset)!=51:
                raise ValueError("Incomplete timings")
            for metric in ("inner_ms","total_measured_ms"):
                vals=[float(r[metric]) for r in subset]
                performance.append(dict(model=model,seed=seed,metric=metric,median=float(np.median(vals)),
                                        p90=float(np.percentile(vals,90))))
    write(tmp/"performance.csv",performance)
    old.atomic_json(tmp/"protocol.json",dict(test_access=True,models=list(MODELS),seeds=list(SEEDS),
                      n_images=51,n_paired=len(refs["soft"]),n_exams=len({r["exam_id"] for r in protocol["test_cases"]}),
                      bootstrap=10000,primary=protocol["primary"],no_training=True,
                      frozen_sha256=m.digest(ROOT/"frozen_protocol.json"),predictions_sha256=m.digest(predroot/"sealed.json")))
    seal(tmp,"complete.json",ROOT/"frozen_protocol.json",dict(prediction_seal_sha256=m.digest(predroot/"sealed.json")))
    tmp.rename(out)
    for r in summary:
        if r["reference"]=="soft" and r["metric"]=="iou":
            print(r["model"],r["region"],round(100*r["mean"],3))
    print("G7 report:",out,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage",choices=("freeze","infer","score"),default="freeze")
    args=cli.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.stage=="infer":
        infer()
    else:
        score()


if __name__=="__main__":
    main()
