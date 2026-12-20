"""Cross-fitted G6b experiment. Validation is never used to fit or calibrate."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from . import g6b_selective_refinement as r
from . import g5_g6_experiments as old
from . import multiatlas_guides as maps
from .g1_g2_atlas import load_cases,SOURCE,SEEDS
from .report_g3b_g4 import bootstrap,read,write,REGIONS

ROOT=Path("results/family_g_05")
BASE=old.BASE
d,o=old.d,old.o
EPOCHS=8
MODELS=("G3b","G6b_add","G6b")


def partition(cases,train,val):
    if len(train)!=234 or len(val)!=50 or len(train)+len(val)!=len(cases):
        raise ValueError("Unexpected original partition")
    exams={}
    for i in train:
        row=cases[i][0]
        fold=int(row["held_out_fold"])
        if row["split"]!="train" or exams.setdefault(row["exam_id"],fold)!=fold:
            raise ValueError("Training exam crosses folds")
    if any(cases[i][0]["split"]!="val" or cases[i][0]["exam_id"] in exams for i in val):
        raise ValueError("Validation exam leakage")
    folds=sorted(set(exams.values()))
    if len(folds)<2:
        raise ValueError("At least two training folds required")
    return {f:([i for i in train if int(cases[i][0]["held_out_fold"])!=f],
               [i for i in train if int(cases[i][0]["held_out_fold"])==f]) for f in folds}


def prepare_data(cases,refs,train,val):
    items,targets={},{}
    for i in train+val:
        _,img,k,_,_=cases[i]
        items[i]=r.prepare(img,k)
        if i in train:
            _,outer,inner,crop,_=items[i]
            a,ca,b,cb,paired=refs[i]
            readers=[(a,ca)]+([(b,cb)] if paired else [])
            targets[i]=r.targets(readers,outer|inner,crop)
    return items,targets


def train_fold(folder,seed,fold,fit,held,items,targets,protocol):
    """Fixed epoch count: held-out cases do not select weights or early stop."""
    folder.mkdir(parents=True,exist_ok=True)
    fold_protocol=dict(parent_sha256=protocol,seed=seed,fold=fold,fit=fit,held=held,epochs=EPOCHS)
    meta=folder/"protocol.json"
    if meta.exists():
        if json.loads(meta.read_text())!=fold_protocol:
            raise ValueError("Fold protocol changed")
    else:
        old.atomic_json(meta,fold_protocol)
    o.set_seed(seed+1000*fold)
    net=r.Refiner().to(d.DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    rng=torch.Generator().manual_seed(seed+1000*fold)
    checkpoint=folder/"resume.pth"
    history=[]
    start_epoch=1
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if state["protocol_sha256"]!=d.digest(meta):
            raise ValueError("Fold resume protocol mismatch")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history=state["history"]
        start_epoch=state["epoch"]+1
        print("Resume/complete",seed,fold,"epoch",start_epoch,flush=True)
    eligible=[i for i in fit if targets[i][1].any()]
    if not eligible or not any((targets[i][0][0]*targets[i][1][0]).sum()>0 for i in eligible):
        raise ValueError("No annotated cortex in fold training bands")
    for epoch in range(start_epoch,EPOCHS+1):
        net.train()
        losses=[]
        start=time.perf_counter()
        for j in torch.randperm(len(eligible),generator=rng).tolist():
            i=eligible[j]
            x=items[i][0]
            y,v=targets[i]
            if torch.rand(1,generator=rng).item()<.5:
                x,y,v=x[...,::-1].copy(),y[...,::-1].copy(),v[...,::-1].copy()
            x,y,v=(torch.from_numpy(a[None]).to(d.DEVICE) for a in (x,y,v))
            opt.zero_grad(set_to_none=True)
            loss=r.loss_fn(net(x),y,v)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),seconds=time.perf_counter()-start))
        old.atomic_torch(checkpoint,dict(epoch=epoch,model=net.state_dict(),optimizer=opt.state_dict(),
                        rng=rng.get_state(),torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                        history=history,protocol_sha256=d.digest(meta)))
        write(folder/"history.csv",history)
        print("G6b",seed,"fold",fold,"epoch",epoch,"loss",round(history[-1]["loss"],5),flush=True)
    if not history or history[-1]["epoch"]!=EPOCHS:
        raise ValueError("Incomplete fold")
    write(folder/"history.csv",history)
    weights=folder/"final.pth"
    old.atomic_torch(weights,{k:v.detach().cpu() for k,v in net.state_dict().items()})
    old.atomic_json(folder/"summary.json",dict(epochs=EPOCHS,sha256=d.digest(weights),
                        parameters=sum(p.numel() for p in net.parameters())))
    return net.eval()


@torch.inference_mode()
def predict(net,items,ids):
    out={}
    for i in ids:
        x,a,b,_,_=items[i]
        if not (a|b).any():
            out[i]=np.zeros((2,*a.shape),np.float32)
        else:
            out[i]=net(torch.from_numpy(x[None]).to(d.DEVICE))[0].sigmoid().cpu().numpy()
    return out


def diagnostics(i,case,refs,base,pred,add,remove,item,model,seed):
    row,_,k,_,_=case
    a,ca,b,cb,paired=refs
    _,outer,inner,crop,width=item
    result=[]
    for ref,y,cap in (("A1",a,ca),("A2",b,cb)):
        if ref=="A2" and not paired:
            continue
        cap=np.asarray(cap,bool)
        missed=(y==1)&~k
        result.append(dict(seed=seed,model=model,filename=row["filename"],exam=row["exam_id"],
            reference=ref,band_width_px=width,missed_cortex=int(missed.sum()),
            reachable_cortex=int((missed[crop]&outer).sum()),
            added_pixels=int(add.sum()),recovered_cortex=int((add&(y==1)).sum()),
            added_not_cortex=int((add&(y!=1)).sum()),
            removed_pixels=int(remove.sum()),removed_outside_manual_capsule=int((remove&~cap).sum()),
            removed_annotated_cortex=int((remove&(y==1)).sum()),
            cortex_iou_before=o.pipe.metrics(base,y)["cortex_iou"],
            cortex_iou_after=o.pipe.metrics(pred,y)["cortex_iou"]))
    return result


def run_seed(root,base_root,seed,cases,inputs,train,val,refs,hashes,items,targets,folds,guides,guide_folder):
    out=root/f"s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    folder=base_root/f"G3b_F8_k3_deform_a0.5_s{seed}"
    base,_,base_sha=old.base_predictions(folder,cases,inputs,val,guides,None,hashes,guide_folder)
    source=Path(__file__).parent
    protocol=dict(seed=seed,source_sha256=d.digest(SOURCE/"folds.csv"),baseline_sha256=base_sha,
                  atlas_sha256=d.digest(guide_folder/"guides.npz"),test_access=False,
                  training_images=len(train),validation_images=len(val),epochs=EPOCHS,
                  fold_ids=list(folds),calibration="training_oof_only_capsule_proxy",
                  min_add=.65,min_remove=.85,min_pixels=100,min_exams=5,min_known=.90,
                  thresholds=list(r.THRESHOLDS),area_limit=r.AREA_LIMIT,ring_fraction=.18,
                  code_sha256={**old.code_hashes(),**{p:d.digest(source/p) for p in
                      (Path(__file__).name,"g6b_selective_refinement.py","report_g3b_g4.py","multiatlas_guides.py")}},
                  annotation_hashes=hashes)
    p=out/"protocol.json"
    if p.exists():
        if json.loads(p.read_text())!=protocol:
            raise ValueError("Protocol changed; choose a new --root")
    else:
        old.atomic_json(p,protocol)
    complete=out/"complete.json"
    if complete.exists():
        saved=json.loads(complete.read_text())
        if any(d.digest(out/name)!=sha for name,sha in saved["sha256"].items()):
            raise ValueError("Completed artifacts changed")
        print("Already completed",out,flush=True)
        return
    oof={}
    ensemble={i:[] for i in val}
    fold_rows=[]
    for fold,(fit,held) in folds.items():
        fit_exams={cases[i][0]["exam_id"] for i in fit}
        if fit_exams&{cases[i][0]["exam_id"] for i in held}:
            raise ValueError("Calibration exam leakage")
        net=train_fold(out/f"fold_{fold}",seed,fold,fit,held,items,targets,d.digest(p))
        oof.update(predict(net,items,held))
        for i,prob in predict(net,items,val).items():
            ensemble[i].append(prob)
        fold_rows.extend(dict(filename=cases[i][0]["filename"],exam=cases[i][0]["exam_id"],
                              held_out_fold=fold) for i in held)
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if set(oof)!=set(train) or len(fold_rows)!=len(train):
        raise ValueError("Incomplete training OOF calibration")
    records=[dict(exam=cases[i][0]["exam_id"],prob=oof[i],x=items[i][0],
                  outer=items[i][1],inner=items[i][2],target=targets[i][0],valid=targets[i][1])
             for i in train]
    thresholds,calibration=r.calibrate(records)
    write(out/"calibration.csv",calibration)
    write(out/"calibration_folds.csv",fold_rows)
    old.atomic_json(out/"thresholds.json",thresholds)
    print("G6b calibrated thresholds",seed,thresholds,flush=True)
    predictions={"G3b":base,"G6b_add":{},"G6b":{}}
    recovery=[]
    edits=out/"edits"
    edits.mkdir(exist_ok=True)
    for i in val:
        row,img,k,_,_=cases[i]
        for model in ("G6b_add","G6b"):
            pred,add,remove=r.apply_ensemble(base[i],k,items[i],ensemble[i],thresholds,model=="G6b_add")
            if not np.array_equal(pred==2,base[i]==2) or not np.array_equal(pred==3,base[i]==3):
                raise ValueError("Protected medulla/CEC altered")
            predictions[model][i]=pred
            recovery.extend(diagnostics(i,cases[i],refs[i],base[i],pred,add,remove,items[i],model,seed))
            if model=="G6b":
                pic=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
                pic[add]=(70,210,90)
                pic[remove]=(65,65,235)
                if not cv2.imwrite(str(edits/row["filename"]),pic):
                    raise OSError("Edit export failed")
    rows=[]
    for model,preds in predictions.items():
        old.export_masks(out,model,preds,cases,val)
        for i in val:
            rows.extend(old.score_rows(preds[i],refs[i],cases[i],model,seed))
    preview_items={i:(items[i][0],items[i][1]|items[i][2],items[i][3],items[i][4]) for i in val}
    old.export_previews(out,predictions,cases,refs,val,None,preview_items)
    write(out/"metrics.csv",rows)
    write(out/"recovery.csv",recovery)
    old.atomic_json(complete,dict(sha256={name:d.digest(out/name) for name in
                   ("metrics.csv","recovery.csv","calibration.csv","thresholds.json","calibration_folds.csv")}))
    print("Completed",out,flush=True)


def report(root,seeds):
    rows=[a for s in seeds for a in read(root/f"s{s}"/"metrics.csv")]
    idx={(a["model"],int(a["seed"]),a["reference"],a["filename"]):a for a in rows}
    if len(idx)!=len(rows):
        raise ValueError("Duplicate validation metric keys")
    summary,contrasts=[],[]
    for ref,n in (("A1_50",50),("A2_49",49),("soft_49",49)):
        names=sorted(a["filename"] for a in rows if a["model"]=="G3b" and int(a["seed"])==seeds[0] and a["reference"]==ref)
        if len(names)!=n:
            raise ValueError("Unexpected reference count")
        exams=[idx["G3b",seeds[0],ref,f]["exam"] for f in names]
        for region in REGIONS:
            for metric in ("dice","iou"):
                key=f"{region}_{metric}"
                vals={m:np.array([[float(idx[m,s,ref,f][key]) for f in names] for s in seeds]) for m in MODELS}
                for m,v in vals.items():
                    summary.append(dict(model=m,reference=ref,region=region,metric=metric,n_images=n,
                        n_exams=len(set(exams)),seeds=";".join(map(str,seeds)),mean=float(v.mean()),
                        seed_sd=float(v.mean(1).std(ddof=1)) if len(seeds)>1 else ""))
                for a,b in (("G6b_add","G3b"),("G6b","G3b"),("G6b","G6b_add")):
                    delta=(vals[a]-vals[b]).mean(0)
                    lo,hi=bootstrap(delta,exams)
                    contrasts.append(dict(model=a,control=b,reference=ref,region=region,metric=metric,
                        n_images=n,n_exams=len(set(exams)),seeds=";".join(map(str,seeds)),delta=float(delta.mean()),
                        p025=float(lo),p975=float(hi)))
    out=root/"report"
    out.mkdir(exist_ok=True)
    write(out/"summary.csv",summary)
    write(out/"contrasts.csv",contrasts)
    old.atomic_json(out/"protocol.json",dict(models=list(MODELS),seeds=seeds,bootstrap=10000,
             unit="exam",test_access=False,exploratory=True,calibration="training_oof_only_capsule_proxy",
             source_sha256=d.digest(SOURCE/"folds.csv")))
    for row in summary:
        if row["reference"]=="soft_49" and row["metric"]=="iou":
            print(row["model"],row["region"],round(100*row["mean"],3))
    print("Report:",out,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=42)
    parser.add_argument("--all-seeds",action="store_true")
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Matched G3b inference requires CUDA")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cases,inputs,_,train,val=load_cases()
    folds=partition(cases,train,val)
    guides,guide_folder=maps.prepare_guides(args.base,cases,inputs,3,True)
    refs,hashes=old.readers_for(cases)
    items,targets=prepare_data(cases,refs,train,val)
    seeds=list(SEEDS) if args.all_seeds else [args.seed]
    args.root.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        run_seed(args.root,args.base,seed,cases,inputs,train,val,refs,hashes,items,targets,folds,guides,guide_folder)
    report(args.root,seeds)


if __name__=="__main__":
    main()
