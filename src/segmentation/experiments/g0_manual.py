"""G0. Frozen F5/F8, predicted or reader-derived native kidney input. Validation only."""
import cv2
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from .report_f11_f14 import RUNS,ROOT,SEEDS
from .report_family_f import load_f,d,o,SOURCE,digest,read,save
from .eval_native_experts import boundary_f1

OUT=Path("results/g0_manual_01")
DOC=Path("docs/experimentos/g0_manual")
ARMS=(5,8)
MODES=("pred","A1","A2","votes")
SCENARIOS=(*MODES,"strict")


def sha(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def inputs_for(image,mask,weights=None):
    # Only image and capsule enter the network. The fourth plane in collate is a dummy.
    crop,(h,w)=o.dimensions(mask)
    item=o.preprocess(({},image,mask,np.zeros_like(image),crop),0)
    x,_,_=o.collate([item])
    if weights is not None:
        k=torch.from_numpy(weights[crop]).to(x.device)
        x[0,2,:h,:w]=k
        x[0,1,:h,:w]=x[0,0,:h,:w]*k
        assert torch.equal(x[0,2,:h,:w],k)
    return x,crop,h,w


def cases():
    ann={r["filename"]:r for r in read(ROOT/"F5_s42/annotations.csv") if r["split"]=="val"}
    rows=sorted((r for r in read(SOURCE/"folds.csv") if r["split"]=="val"),key=lambda r:r["filename"])
    assert len(rows)==len(ann)==50 and len({r["exam_id"] for r in rows})==40
    for number,row in enumerate(rows,1):
        name=row["filename"]
        ref=ann[name]
        img=o.pipe.read_gray(o.FULL/"images"/name)
        assert sha(img)==row["full_sha256"]
        a,ca,_=o.labels(name,1)
        b,cb,_=o.labels(name,2)
        assert sha(a)==ref["sha256_a"] and sha(b)==ref["sha256_b"]
        kidney=o.pipe.read_gray(SOURCE/"val"/name)>0
        assert img.shape==ca.shape==cb.shape==kidney.shape
        assert ca.any() and cb.any() and (a==1).any() and (b==1).any()
        votes=(ca.astype("float32")+cb)*.5
        masks=dict(pred=kidney,A1=ca,A2=cb,votes=votes>=.5,strict=votes==1)
        base=dict(case=f"V{number:02}",filename=name,exam=row["exam_id"],paired=int(ref["paired"]),
                  identical=int(np.array_equal(a,b)),height=img.shape[0],width=img.shape[1])
        yield base,img,a,b,masks,votes


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    o.set_seed(42)
    DOC.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    records=list(cases())
    assert sum(r[0]["paired"] for r in records)==49
    assert sum(r[0]["identical"] for r in records)==4
    geometry=[]
    for base,img,a,b,masks,votes in records:
        for mode in MODES:
            k=masks[mode]
            crop,(h,w)=o.dimensions(k)
            roi=k[crop]
            assert roi.sum()==k.sum()
            geometry.append(dict(**base,mode=mode,y=crop[0].start,x=crop[1].start,h=h,w=w,
                image_sha256=sha(img),mask_sha256=sha(votes if mode=="votes" else k),
                capsule_pixels=int(k.sum()),disputed_pixels=int((votes==.5).sum())))
    save("geometria.csv",geometry,DOC)
    for arm in ARMS:
        for seed in SEEDS:
            tag=f"F{arm}_s{seed}"
            folder=RUNS[tag]
            summary=json.loads((folder/"summary.json").read_text())
            protocol=json.loads((folder/"protocol.json").read_text())
            assert digest(folder/"best.pth")==summary["sha256"]
            assert protocol["human"]=="soft" and protocol["resolution"]=="native"
            assert digest(folder/"annotations.csv")==digest(ROOT/"F5_s42/annotations.csv")
            dest=OUT/tag
            dest.mkdir(exist_ok=False)
            net=load_f(arm,folder/"best.pth")
            assert not net.training
            meta=dict(model=f"F{arm}",seed=seed,epoch=summary["epoch"],sha256=summary["sha256"],
                      parameters=summary["parameters"],checkpoint_MB=(folder/"best.pth").stat().st_size/1e6)
            (dest/"checkpoint.json").write_text(json.dumps(meta,indent=2))
            losses=[]
            times=[]
            for _,img,_,_,masks,_ in records[:3]:
                x,crop,h,w=inputs_for(img,masks["pred"])
                net(x,[(h,w)])
            for i,(base,img,a,b,masks,votes) in enumerate(records):
                name=base["filename"]
                # Rotate order to reduce bias from thermal drift.
                for mode in MODES[i%4:]+MODES[:i%4]:
                    mask=masks[mode]
                    x,crop,h,w=inputs_for(img,mask,votes if mode=="votes" else None)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter()
                    z=net(x,[(h,w)])[:,:,:h,:w]
                    torch.cuda.synchronize()
                    elapsed=1000*(time.perf_counter()-start)
                    assert z.shape==(1,4,h,w) and torch.isfinite(z).all()
                    prob=z[0].softmax(0)
                    label=d.full_labels(prob,({},img,mask,a,crop))
                    if mode=="pred":
                        original=o.pipe.read_gray(ROOT/"mascaras"/tag/(name+".png"))
                        assert np.array_equal(label,original),(tag,name)
                    path=dest/mode
                    path.mkdir(exist_ok=True)
                    stem=base["case"]
                    assert cv2.imwrite(str(path/(stem+".png")),label)
                    assert np.array_equal(label,o.pipe.read_gray(path/(stem+".png")))
                    p=prob[1].cpu().numpy()
                    p[~mask[crop]]=0
                    np.save(path/(stem+".npy"),p)
                    hdr=dict(**base,model=f"F{arm}",seed=seed,mode=mode)
                    times.append(dict(**hdr,h=h,w=w,ms=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20))
                    if mode=="votes":
                        strict=label.copy()
                        strict[~masks["strict"]]=0
                        (dest/"strict").mkdir(exist_ok=True)
                        assert cv2.imwrite(str(dest/"strict"/(stem+".png")),strict)
                    for reader,truth in (("A1",a),("A2",b)):
                        if reader=="A2" and not base["paired"]:
                            continue
                        y=truth[crop].copy()
                        y[~mask[crop]]=0
                        sdf=torch.from_numpy(o.distances(y))[None].cuda()
                        y=torch.from_numpy(y)[None].long().cuda()
                        tv=d.cortical_tversky(z,y,torch.ones_like(y,dtype=torch.bool))
                        losses.append(dict(**hdr,reader=reader,cortex_tversky=tv.item(),
                            **dict(zip(o.NAMES,o.losses(z,y,sdf).tolist()))))
                if (i+1)%10==0:
                    print(tag,i+1,flush=True)
            save("losses.csv",losses,dest)
            save("inference.csv",times,dest)
            del net


if __name__=="__main__":
    main()
