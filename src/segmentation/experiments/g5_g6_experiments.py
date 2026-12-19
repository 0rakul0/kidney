"""Evaluate G5 registration and train G6 peripheral recovery against G3b-F8.

Only existing train/validation cases are loaded. G5 freezes the F8 checkpoint.
G6 learns outside the predicted capsule, with the intrarenal prediction fixed.
"""
import argparse
import json
import os
import time
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from . import distill_native_inner as d, human_consensus as human
from . import multiatlas_guides as maps
from . import g5_internal_registration as reg
from . import g6_cortical_recovery as rec
from .anatomical_fusion import GuidedFamily,pack_guides
from .family_f import FamilyF
from .g1_g2_atlas import load_cases,SOURCE,SEEDS
from .report_g3b_g4 import bootstrap,read,write,REGIONS

ROOT=Path("results/family_g_04")
BASE=Path("results/family_g_03")
o=d.oof


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+".tmp")
    with temp.open("w",encoding="utf-8") as f:
        json.dump(value,f,indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)


def atomic_torch(path,value):
    temp=path.with_suffix(path.suffix+".tmp")
    with temp.open("wb") as f:
        torch.save(value,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)


def bytes_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def code_hashes():
    root=Path(__file__).parent
    return {p:d.digest(root/p) for p in (Path(__file__).name,"g5_internal_registration.py",
          "g6_cortical_recovery.py","anatomical_fusion.py","anatomical_router.py",
          "family_f.py","family_hybrid.py","scale_experts.py","distill_native_inner.py",
          "train_oof_resolutions.py","human_consensus.py")}


def readers_for(cases):
    refs={}
    hashes=[]
    for i,(row,img,k,a,_) in enumerate(cases):
        a1,ca,_=o.labels(row["filename"],1)
        b,cb,_=o.labels(row["filename"],2)
        if not np.array_equal(a,a1) or any(x.shape!=img.shape for x in (a,b,ca,cb)):
            raise ValueError("Annotation shape or content changed")
        paired=all(np.any(b==c) for c in (1,2,3))
        refs[i]=(a,ca,b,cb,paired)
        hashes.append(dict(filename=row["filename"],split=row["split"],
                           exam=row["exam_id"],sha256_a=bytes_hash(a),sha256_b=bytes_hash(b),
                           capsule_a=bytes_hash(ca),capsule_b=bytes_hash(cb),paired=int(paired)))
    return refs,hashes


@torch.inference_mode()
def base_predictions(base_folder,cases,inputs,val,guides,refined,hashes,guide_folder):
    protocol=json.loads((base_folder/"protocol.json").read_text())
    summary=json.loads((base_folder/"summary.json").read_text())
    if protocol["arm"]!=8 or protocol["variant"]!="G3b" or protocol["k"]!=3 or not protocol["deformable"] or protocol["atlas_alpha"]!=.5:
        raise ValueError("Expected matched G3b-F8 k3 deform alpha .5")
    if protocol.get("test_access") or protocol["atlas_sha256"]!=d.digest(guide_folder/"guides.npz"):
        raise ValueError("Different atlas or unexpected test access")
    for name in ("folds.csv","annotations.csv"):
        path=SOURCE/name if name=="folds.csv" else base_folder/name
        if protocol["sha256"][name]!=d.digest(path):
            raise ValueError("Changed baseline manifest "+name)
    original={r["filename"]:r for r in read(base_folder/"annotations.csv")}
    if len(original)!=len(hashes) or any(
        original[r["filename"]][h]!=r[h] for r in hashes for h in ("sha256_a","sha256_b")):
        raise ValueError("Annotations differ from baseline")
    path=base_folder/"best.pth"
    if d.digest(path)!=summary["sha256"]:
        raise ValueError("Baseline checkpoint checksum mismatch")
    net=GuidedFamily(FamilyF(8),"G3b",.5).to(d.DEVICE).eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    expected={r["filename"]:float(r["mean_foreground_iou"]) for r in
              read(base_folder/f"val_{summary['epoch']}.csv")}
    base,g5={},{}
    for i in val:
        row,_,kidney,a,_=cases[i]
        x,_,_=o.collate([inputs[i]])
        h,w=inputs[i].shape[-2:]
        g=pack_guides([guides[i]],x.shape[-2:],x.device)
        z=net(x,[(h,w)],guide=g)[0,:,:h,:w]
        pred=d.full_labels(z.softmax(0),cases[i])
        archived=o.pipe.read_gray(base_folder/"masks"/row["filename"])
        if not np.array_equal(pred,archived) or not np.isclose(o.pipe.metrics(pred,a)["mean_foreground_iou"],
                                    expected[row["filename"]],rtol=0,atol=1e-8):
            raise ValueError("Reloaded baseline differs from archived prediction: "+row["filename"])
        base[i]=pred
        if refined is not None:
            g=pack_guides([refined[i]],x.shape[-2:],x.device)
            z=net(x,[(h,w)],guide=g)[0,:,:h,:w]
            g5[i]=d.full_labels(z.softmax(0),cases[i])
    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return base,g5,summary["sha256"]


def peripheral_data(cases,refs,train,val,fraction):
    inputs,targets={},{}
    for i in train+val:
        row,img,k,_,_=cases[i]
        planes,ring,crop,width=rec.peripheral_input(img,k,fraction)
        inputs[i]=(planes,ring,crop,width)
        if i in train:
            a,ca,b,cb,paired=refs[i]
            readers=[(a,ca)]+([(b,cb)] if paired else [])
            target,valid=rec.supervision(readers,ring,crop)
            targets[i]=(target,valid)
    return inputs,targets


@torch.inference_mode()
def recovery_predictions(net,items,cases,val,base,threshold):
    net.eval()
    result,added,probabilities={},{},{}
    for i in val:
        planes,ring,crop,_=items[i]
        if ring.any():
            prob=net(torch.from_numpy(planes[None]).to(d.DEVICE))[0].sigmoid().cpu().numpy()
        else:
            prob=np.zeros(ring.shape,np.float32)
        result[i],added[i]=rec.combine(base[i],cases[i][2],prob,ring,crop,threshold)
        probabilities[i]=prob
    return result,added,probabilities


def train_recovery(out,seed,cases,refs,train,val,items,targets,base,protocol,threshold):
    out.mkdir(parents=True,exist_ok=True)
    path=out/"recovery_protocol.json"
    if path.exists():
        if json.loads(path.read_text())!=protocol:
            raise ValueError("Recovery protocol changed; use a new --root")
    else:
        atomic_json(path,protocol)
    resume=out/"resume.pth"
    final=out/"recovery_summary.json"
    checkpoint=out/"recovery_best.pth"
    o.set_seed(seed)
    net=rec.RecoveryNet().to(d.DEVICE)
    if final.exists():
        saved=json.loads(final.read_text())
        if d.digest(checkpoint)!=saved["sha256"]:
            raise ValueError("Recovery checkpoint checksum mismatch")
        net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        print("Already trained recovery",seed,flush=True)
        return net
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    rng=torch.Generator().manual_seed(seed)
    history=[]
    best=-1.
    best_state=None
    best_epoch=0
    stale=0
    anchor=-1.
    start_epoch=1
    if resume.exists():
        state=torch.load(resume,map_location="cpu",weights_only=True)
        if state["protocol_sha256"]!=d.digest(path):
            raise ValueError("Resume protocol mismatch")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history,best,best_state,best_epoch,stale,anchor=(state[k] for k in
                ("history","best","best_state","best_epoch","stale","anchor"))
        start_epoch=state["epoch"]+1
        print("Resuming G6",seed,"from epoch",start_epoch,flush=True)
    eligible=[i for i in train if targets[i][1].any()]
    if not eligible or not any(targets[i][0].sum()>0 for i in eligible):
        raise ValueError("No annotated positive cortical recovery training pixels")
    for epoch in range(start_epoch,21):
        if stale>=5:
            break
        net.train()
        loss_values=[]
        start=time.perf_counter()
        for j in torch.randperm(len(eligible),generator=rng).tolist():
            i=eligible[j]
            x=items[i][0]
            y,v=targets[i]
            if torch.rand(1,generator=rng).item()<.5:
                x,y,v=x[...,::-1].copy(),y[:,::-1].copy(),v[:,::-1].copy()
            x,y,v=(torch.from_numpy(t[None]).to(d.DEVICE) for t in (x,y,v))
            opt.zero_grad(set_to_none=True)
            loss=rec.recovery_loss(net(x),y,v)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite recovery loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            loss_values.append(float(loss.detach()))
        pred,_,_=recovery_predictions(net,items,cases,val,base,threshold)
        score=float(np.mean([o.pipe.metrics(pred[i],refs[i][0])["cortex_iou"] for i in val]))
        if score>best:
            best,best_epoch=score,epoch
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if score>=anchor+.001:
            anchor,stale=score,0
        else:
            stale+=1
        history.append(dict(epoch=epoch,loss=float(np.mean(loss_values)),cortex_iou_A1=score,
                            stale=stale,train_and_val_seconds=time.perf_counter()-start))
        atomic_torch(resume,dict(epoch=epoch,net=net.state_dict(),optimizer=opt.state_dict(),
                     rng=rng.get_state(),torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                     history=history,best=best,best_state=best_state,best_epoch=best_epoch,
                     stale=stale,anchor=anchor,protocol_sha256=d.digest(path)))
        write(out/"recovery_history.csv",history)
        print("G6",seed,epoch,round(score,6),"stale",stale,flush=True)
    if best_state is None:
        raise ValueError("No completed recovery epoch")
    # Rebuild history even if a crash occurred between checkpoint and CSV writes.
    write(out/"recovery_history.csv",history)
    atomic_torch(checkpoint,best_state)
    atomic_json(final,dict(epoch=best_epoch,cortex_iou_A1=best,epochs_run=history[-1]["epoch"],
                           sha256=d.digest(checkpoint),parameters=sum(p.numel() for p in net.parameters())))
    net.load_state_dict(best_state)
    return net


def score_rows(pred,refs,case,model,seed):
    a,_,b,_,paired=refs
    row=case[0]
    metrics={"A1_50":o.pipe.metrics(pred,a)}
    if paired:
        metrics.update(A2_49=o.pipe.metrics(pred,b),soft_49=human.score_pair(pred,a,b))
    return [dict(model=model,seed=seed,filename=row["filename"],exam=row["exam_id"],
                 reference=ref,**{f"{r}_{m}":float(v[f"{r}_{m}"]) for r in REGIONS for m in ("dice","iou")})
            for ref,v in metrics.items()]


def export_masks(out,name,preds,cases,val):
    folder=out/"masks"/name
    folder.mkdir(parents=True,exist_ok=True)
    for i in val:
        if not cv2.imwrite(str(folder/cases[i][0]["filename"]),preds[i]):
            raise OSError("Mask export failed")


def export_previews(out,predictions,cases,refs,val,refined,items):
    folder=out/"previews"
    folder.mkdir(exist_ok=True)
    colors=np.array([[0,0,0],[60,180,240],[180,90,150],[60,210,80]],np.uint8)
    def tile(img,mask,label):
        panel=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
        if mask is not None:
            fg=mask>0
            panel[fg]=(.45*panel[fg]+.55*colors[mask[fg]]).astype(np.uint8)
        h,w=panel.shape[:2]
        scale=min(300/w,220/h)
        panel=cv2.resize(panel,(max(1,round(w*scale)),max(1,round(h*scale))))
        canvas=np.zeros((250,300,3),np.uint8)
        canvas[25:25+panel.shape[0],:panel.shape[1]]=panel
        cv2.putText(canvas,label,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        return canvas
    for i in val:
        row,img,k,_,crop=cases[i]
        a,_,b,_,_=refs[i]
        region=items[i][2] if items is not None and k.any() else crop
        panels=[tile(img[region],None,"Ultrasound")]
        for name,pred in predictions.items():
            panels.append(tile(img[region],pred[i][region],name))
        if refined is not None:
            g=refined[i]
            full=np.zeros_like(a)
            full[crop]=np.where(g[4]>1e-6,g[:3].argmax(0)+1,0).astype(np.uint8)
            panels.append(tile(img[region],full[region],"G5 atlas"))
        if items is not None:
            band=np.zeros_like(a)
            band[items[i][2]]=items[i][1].astype(np.uint8)
            panels.append(tile(img[region],band[region],"G6 eligible band"))
        panels.extend([tile(img[region],a[region],"A1"),tile(img[region],b[region],"A2")])
        while len(panels)%3:
            panels.append(np.zeros_like(panels[0]))
        image=np.vstack([np.hstack(panels[j:j+3]) for j in range(0,len(panels),3)])
        if not cv2.imwrite(str(folder/row["filename"]),image):
            raise OSError("Preview export failed")


def report(root,seeds,stage):
    models=("G3b","G5") if stage=="g5" else (("G3b","G6") if stage=="g6" else ("G3b","G5","G6","G5_G6"))
    rows=[r for s in seeds for r in read(root/f"{stage}_s{s}"/"metrics.csv")]
    indexed={(r["model"],int(r["seed"]),r["reference"],r["filename"]):r for r in rows}
    if len(indexed)!=len(rows):
        raise ValueError("Duplicate metric keys")
    summaries,contrasts=[],[]
    for ref,n in (("A1_50",50),("A2_49",49),("soft_49",49)):
        names=sorted(r["filename"] for r in rows if r["model"]=="G3b" and int(r["seed"])==seeds[0] and r["reference"]==ref)
        if len(names)!=n:
            raise ValueError("Unexpected reference size")
        exams=[indexed["G3b",seeds[0],ref,f]["exam"] for f in names]
        for region in REGIONS:
            for metric in ("dice","iou"):
                key=f"{region}_{metric}"
                v={m:np.array([[float(indexed[m,s,ref,f][key]) for f in names] for s in seeds]) for m in models}
                for m,arr in v.items():
                    summaries.append(dict(model=m,reference=ref,region=region,metric=metric,
                      n_images=n,n_exams=len(set(exams)),seeds=";".join(map(str,seeds)),mean=float(arr.mean()),
                      seed_sd=float(arr.mean(1).std(ddof=1)) if len(seeds)>1 else ""))
                pairs=[(m,"G3b") for m in models[1:]]
                if stage=="both":
                    pairs.extend([("G5_G6","G5"),("G5_G6","G6")])
                for a,b in pairs:
                    delta=(v[a]-v[b]).mean(0)
                    lo,hi=bootstrap(delta,exams)
                    contrasts.append(dict(model=a,control=b,reference=ref,region=region,metric=metric,
                      n_images=n,n_exams=len(set(exams)),seeds=";".join(map(str,seeds)),
                      delta=float(delta.mean()),p025=float(lo),p975=float(hi)))
    out=root/f"report_{stage}"
    out.mkdir(exist_ok=True)
    write(out/"summary.csv",summaries)
    write(out/"contrasts.csv",contrasts)
    atomic_json(out/"protocol.json",dict(models=models,seeds=seeds,unit="exam",bootstrap=10000,
                test_access=False,exploratory=True,conditional_on_selected_validation_weights=True,
                source_sha256=d.digest(SOURCE/"folds.csv")))
    for r in summaries:
        if r["reference"]=="soft_49" and r["metric"]=="iou":
            print(r["model"],r["region"],round(100*r["mean"],3))
    print("Report:",out,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage",choices=("g5","g6","both"),default="both")
    cli.add_argument("--root",type=Path,default=ROOT)
    cli.add_argument("--base",type=Path,default=BASE)
    cli.add_argument("--seed",type=int,choices=SEEDS,default=42)
    cli.add_argument("--all-seeds",action="store_true")
    cli.add_argument("--ring",type=float,default=.18)
    cli.add_argument("--threshold",type=float,default=.5)
    args=cli.parse_args()
    if not (0<args.ring<=.5 and 0<args.threshold<1):
        cli.error("Invalid ring fraction or threshold")
    if not torch.cuda.is_available():
        raise RuntimeError("Matched G3b inference requires CUDA")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cases,inputs,_,train,val=load_cases()
    guides,guide_folder=maps.prepare_guides(args.base,cases,inputs,3,True)
    refs,hashes=readers_for(cases)
    seeds=list(SEEDS) if args.all_seeds else [args.seed]
    args.root.mkdir(parents=True,exist_ok=True)
    refined=None
    if args.stage!="g6":
        refined,registration={},[]
        for i in val:
            row,img,k,_,crop=cases[i]
            refined[i],info=reg.refine(img[crop],k[crop],guides[i])
            registration.append(dict(filename=row["filename"],exam=row["exam_id"],**info))
        write(args.root/"g5_registration.csv",registration)
    items=None
    if args.stage!="g5":
        items,targets=peripheral_data(cases,refs,train,val,args.ring)
    for seed in seeds:
        out=args.root/f"{args.stage}_s{seed}"
        out.mkdir(exist_ok=True)
        base_folder=args.base/f"G3b_F8_k3_deform_a0.5_s{seed}"
        # Verify the source before treating a previous run as reusable.
        base,g5,checkpoint_sha=base_predictions(base_folder,cases,inputs,val,guides,refined,hashes,guide_folder)
        protocol=dict(seed=seed,stage=args.stage,source_sha256=d.digest(SOURCE/"folds.csv"),
                      atlas_sha256=d.digest(guide_folder/"guides.npz"),baseline_sha256=checkpoint_sha,
                      code_sha256=code_hashes(),ring_fraction=args.ring,threshold=args.threshold,
                      epochs=20,patience=5,min_delta=.001,lr=.001,weight_decay=.01,
                      training_images=len(train),validation_images=len(val),test_access=False,
                      annotation_hashes=hashes)
        p=out/"protocol.json"
        if p.exists() and json.loads(p.read_text())!=protocol:
            raise ValueError("Experiment protocol changed; choose a new --root")
        atomic_json(p,protocol)
        if (out/"complete.json").exists():
            saved=json.loads((out/"complete.json").read_text())
            if d.digest(out/"metrics.csv")!=saved["metrics_sha256"]:
                raise ValueError("Completed metrics checksum mismatch")
            print("Already completed",out,flush=True)
            continue
        predictions={"G3b":base}
        if refined is not None:
            predictions["G5"]=g5
        if args.stage!="g5":
            net=train_recovery(out,seed,cases,refs,train,val,items,targets,base,protocol,args.threshold)
            recovered,added,prob=recovery_predictions(net,items,cases,val,base,args.threshold)
            predictions["G6"]=recovered
            if refined is not None:
                predictions["G5_G6"]={i:rec.combine(g5[i],cases[i][2],prob[i],
                    items[i][1],items[i][2],args.threshold)[0] for i in val}
            recovery=[]
            for i in val:
                row,_,k,_,_=cases[i]
                _,ring,crop,width=items[i]
                a,_,b,_,_=refs[i]
                if not np.array_equal(recovered[i][k],base[i][k]):
                    raise ValueError("Recovery altered inside-capsule labels")
                for ref,y in (("A1",a),("A2",b)):
                    missed=(y==1)&~k
                    recovery.append(dict(filename=row["filename"],exam=row["exam_id"],reference=ref,
                        band_width_px=width,missed_cortex=int(missed.sum()),
                        reachable_cortex=int((missed[crop]&ring).sum()),added_pixels=int(added[i].sum()),
                        recovered_cortex=int((added[i]&missed).sum()),
                        added_not_cortex=int((added[i]&(y!=1)).sum())))
            write(out/"recovery.csv",recovery)
            del net
        rows=[]
        for name,pred in predictions.items():
            export_masks(out,name,pred,cases,val)
            for i in val:
                rows.extend(score_rows(pred[i],refs[i],cases[i],name,seed))
        export_previews(out,predictions,cases,refs,val,refined,items)
        write(out/"metrics.csv",rows)
        atomic_json(out/"complete.json",dict(metrics_sha256=d.digest(out/"metrics.csv")))
        print("Completed",out,flush=True)
    report(args.root,seeds,args.stage)


if __name__=="__main__":
    main()
