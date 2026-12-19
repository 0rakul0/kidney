"""Cache cross-fitted Multi-Atlas maps, evaluate with the original F metrics."""
import json
import time
from pathlib import Path
import numpy as np
import torch
import cv2
from . import anatomical_multiatlas as ma
from .anatomical_fusion import geometry, pack_guides
from .g1b_multiatlas import library_for
from .g1_g2_atlas import sha, SOURCE
from . import distill_native_inner as d
from . import human_consensus as human

o = d.oof


def prepare_guides(root, cases, inputs, k=3, deformable=True):
    """One training-only library, exclude exam AND fold for training queries.

    Validation queries use the full training donor library. The image used
    for retrieval is raw (before CLAHE), exactly as in G1b/G2b.
    """
    train = [i for i,c in enumerate(cases) if c[0]["split"] == "train"]
    val = [i for i,c in enumerate(cases) if c[0]["split"] == "val"]
    if len(train) != 234 or len(val) != 50 or len(cases) != len(train)+len(val):
        raise ValueError("Unexpected original train/validation partition")
    train_exams = {cases[i][0]["exam_id"] for i in train}
    val_exams = {cases[i][0]["exam_id"] for i in val}
    if train_exams & val_exams:
        raise ValueError("Shared training/validation exam")
    folds = {}
    for i in train:
        row = cases[i][0]
        fold = int(row["held_out_fold"])
        if folds.setdefault(row["exam_id"], fold) != fold:
            raise ValueError("Training exam crosses folds")
    library, manifest = library_for(cases, train)
    source = Path(__file__).parent
    protocol = dict(k=k, deformable=deformable, train_only=True, test_access=False,
                    source_sha256=d.digest(SOURCE/"folds.csv"),
                    code={name:d.digest(source/name) for name in
                          ("anatomical_multiatlas.py", "anatomical_atlas.py",
                           "anatomical_fusion.py", "g1b_multiatlas.py", Path(__file__).name)},
                    library=manifest,
                    queries=[dict(index=i, filename=c[0]["filename"], exam=c[0]["exam_id"],
                                  split=c[0]["split"], fold=int(c[0]["held_out_fold"]),
                                  image_sha256=sha(c[1][c[4]]),
                                  capsule_sha256=sha(c[2][c[4]]))
                             for i,c in enumerate(cases)])
    folder = root / ("guides_k%d_%s" % (k, "deform" if deformable else "affine"))
    if folder.exists():
        saved = json.loads((folder/"protocol.json").read_text(encoding="utf-8"))
        if saved["protocol"] != protocol:
            raise ValueError("Guide inputs changed; use a new --root")
        for name, expected in saved["sha256"].items():
            if d.digest(folder/name) != expected:
                raise ValueError("Guide cache checksum mismatch: " + name)
        with np.load(folder/"guides.npz", allow_pickle=False) as f:
            guides = {i:f[str(i)] for i in range(len(cases))}
        for i,g in guides.items():
            if g.shape != (7,*inputs[i].shape[-2:]) or not np.isfinite(g).all():
                raise ValueError("Invalid cached guide")
        print("Reusing verified guides:", folder, flush=True)
        return guides, folder
    temp = folder.with_name(folder.name + ".building")
    temp.mkdir(parents=True, exist_ok=False)
    guides, rows, selected = {}, [], []
    for i,(row,img,kidney,_,crop) in enumerate(cases):
        fold = int(row["held_out_fold"]) if row["split"]=="train" else None
        start = time.perf_counter()
        mask = kidney[crop]
        g, donors = ma.project(img[crop], mask, library, k=k,
                               exclude_fold=fold, exclude_exam=row["exam_id"],
                               deformable=deformable)
        guides[i] = np.concatenate((g,geometry(mask)), axis=0)
        if guides[i].shape != (7,*inputs[i].shape[-2:]) or not np.isfinite(guides[i]).all():
            raise ValueError("Invalid guide for " + row["filename"])
        for donor in donors:
            if donor["donor_exam"] == row["exam_id"] or (fold is not None and donor["donor_fold"]==fold):
                raise ValueError("Self/fold donor leakage")
            if donor["donor_exam"] not in train_exams:
                raise ValueError("Non-training donor")
            selected.append(dict(filename=row["filename"],exam=row["exam_id"],split=row["split"],**donor))
        if len({p["donor_exam"] for p in donors}) != len(donors):
            raise ValueError("Repeated donor exam")
        support = g[4][mask]
        rows.append(dict(filename=row["filename"],exam=row["exam_id"],split=row["split"],
                         excluded_fold=fold,n_donors=len(donors),
                         mean_support=float(support.mean()) if support.size else 0.,
                         supported_fraction=float((support>1e-6).mean()) if support.size else 0.,
                         preparation_ms=1000*(time.perf_counter()-start)))
        if (i+1)%25==0:
            print("Multi-Atlas guides",i+1,"/",len(cases),flush=True)
    o.write_csv(temp/"library.csv",manifest)
    if not selected:
        raise ValueError("No atlas donors selected")
    o.write_csv(temp/"donors.csv",selected)
    o.write_csv(temp/"registration.csv",rows)
    np.savez_compressed(temp/"guides.npz",**{str(i):g for i,g in guides.items()})
    files = ("library.csv","donors.csv","registration.csv","guides.npz")
    (temp/"protocol.json").write_text(json.dumps(dict(protocol=protocol,
         sha256={name:d.digest(temp/name) for name in files}),indent=2),encoding="utf-8")
    temp.rename(folder)
    return guides, folder


@torch.no_grad()
def evaluate(net,cases,inputs,val,sdf,extra,paired,out,epoch,guides):
    """Match distill_native_inner.evaluate with explicit native guide input."""
    net.eval()
    rows, second, soft_rows = [], [], []
    for i in val:
        x,y,_ = o.collate([inputs[i]])
        h,w = inputs[i].shape[1:]
        g = pack_guides([guides[i]],x.shape[-2:],x.device)
        z = net(x,[(h,w)],guide=g)[:,:,:h,:w]
        pred = d.full_labels(z[0].softmax(0),cases[i])
        b,bc = extra[i]
        name = cases[i][0]["filename"]
        mask = pred==1
        hits = (mask & (b==1)).sum()
        record = dict(filename=name,paired=int(paired[i]),cortex_dice=o.pipe.binary_dice(mask,b==1),
                      cortex_iou=hits/max(1,(mask|(b==1)).sum()),
                      cortex_recall=hits/max(1,(b==1).sum()),
                      cortex_precision=hits/max(1,mask.sum()))
        if paired[i]:
            record.update(o.pipe.metrics(pred,b))
            yt=torch.from_numpy(bc)[None].to(x.device).long()
            dist=torch.from_numpy(o.distances(bc))[None].to(x.device)
            record.update(zip(o.NAMES,o.losses(z,yt,dist).tolist()))
            record["cortex_tversky"]=d.cortical_tversky(z,yt,torch.ones_like(yt,dtype=torch.bool)).item()
            soft_rows.append(dict(filename=name,**human.score_pair(pred,cases[i][3],b)))
        second.append(record)
        values=o.losses(z,y[:,:h,:w],sdf[i].to(x.device))
        tv=d.cortical_tversky(z,y[:,:h,:w],torch.ones_like(y[:,:h,:w],dtype=torch.bool))
        truth=cases[i][3]==1
        hits=int((truth & mask).sum())
        rows.append(dict(filename=name,cortex_tversky=tv.item(),
                         cortex_recall=hits/max(1,int(truth.sum())),
                         cortex_precision=hits/max(1,int(mask.sum())),
                         **o.pipe.metrics(pred,cases[i][3]),**dict(zip(o.NAMES,values.tolist()))))
    second.sort(key=lambda r:-r["paired"])
    o.write_csv(out/f"reader2_{epoch}.csv",second)
    o.write_csv(out/f"soft_{epoch}.csv",soft_rows)
    return d.avg(rows),rows


@torch.inference_mode()
def benchmark(net,inputs,val,guides):
    """Model latency only; atlas preparation is recorded separately."""
    net.eval()
    times=[]
    for i in val[:3]+val:
        x,_,_=o.collate([inputs[i]])
        h,w=inputs[i].shape[1:]
        g=pack_guides([guides[i]],x.shape[-2:],x.device)
        torch.cuda.synchronize()
        start=time.perf_counter()
        net(x,[(h,w)],guide=g)
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
    return dict(median_ms=float(np.median(times[3:])),p90_ms=float(np.percentile(times[3:],90)),
                latency_scope="model_only_precomputed_atlas")


@torch.inference_mode()
def export_best(net,cases,inputs,val,guides,extra,out,expected_rows):
    """Save full-resolution masks and local comparison panels for the selected epoch."""
    net.eval()
    expected={r["filename"]:float(r["mean_foreground_iou"]) for r in expected_rows}
    (out/"masks").mkdir(exist_ok=False)
    (out/"previews").mkdir(exist_ok=False)
    if net.variant=="G4":
        (out/"attention").mkdir(exist_ok=False)
    palette=np.array([[0,0,0],[60,180,240],[180,90,150],[60,210,80]],np.uint8)
    def tile(image, label, mask=None):
        panel=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        if mask is not None:
            fg=mask>0
            panel[fg]=(.45*panel[fg]+.55*palette[mask[fg]]).astype(np.uint8)
        h,w=panel.shape[:2]
        scale=min(300/w,220/h)
        panel=cv2.resize(panel,(max(1,round(w*scale)),max(1,round(h*scale))))
        canvas=np.zeros((250,300,3),np.uint8)
        canvas[25:25+panel.shape[0],:panel.shape[1]]=panel
        cv2.putText(canvas,label,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        return canvas
    for i in val:
        row,img,kidney,a,crop=cases[i]
        name=row["filename"]
        x,_,_=o.collate([inputs[i]])
        h,w=inputs[i].shape[1:]
        g=pack_guides([guides[i]],x.shape[-2:],x.device)
        z,aux=net(x,[(h,w)],return_aux=True,guide=g)
        pred=d.full_labels(z[0,:,:h,:w].softmax(0),cases[i])
        score=o.pipe.metrics(pred,a)["mean_foreground_iou"]
        if not np.isclose(score,expected[name],rtol=0,atol=1e-8):
            raise ValueError("Reloaded mask metric differs: "+name)
        if not cv2.imwrite(str(out/"masks"/name),pred):
            raise OSError("Mask export failed")
        atlas=np.where(guides[i][4]>1e-6,guides[i][:3].argmax(0)+1,0).astype(np.uint8)
        b,_=extra[i]
        panels=[tile(img[crop],"Ultrasound"),tile(img[crop],"Multi-Atlas",atlas),
                tile(img[crop],net.variant,pred[crop]),tile(img[crop],"A1",a[crop]),
                tile(img[crop],"A2",b[crop])]
        if "atlas_attention" in aux:
            att=aux["atlas_attention"].float()
            att=torch.nn.functional.interpolate(att,size=(att.shape[-2]*8,att.shape[-1]*8),
                                                mode="bilinear",align_corners=False)[0,0,:h,:w]
            att=att.cpu().numpy()*kidney[crop]
            np.save(out/"attention"/(Path(name).stem+".npy"),att)
            panels.append(tile(np.uint8(np.clip(att,0,1)*255),"Atlas attention"))
        else:
            panels.append(np.zeros_like(panels[0]))
        if not cv2.imwrite(str(out/"previews"/name),np.vstack((np.hstack(panels[:3]),np.hstack(panels[3:])))):
            raise OSError("Preview export failed")
