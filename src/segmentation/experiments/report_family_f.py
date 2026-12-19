"""Rebuild tables, verify selected checkpoints, measure contours and routing."""
import argparse
import time
import json
import cv2
import numpy as np
import torch
from pathlib import Path
from .train_family_f import ROOT,BASE,SOURCE,FamilyF,d,o
from .report_human_consensus import collect,read,save,digest,data
from .eval_native_experts import boundary_f1,means,CLASSES,SCALES,load as load_e

DEST=Path("docs/experimentos/familia_f")
ROUTES=("expert_cortex","expert_medulla","expert_cec","expert_edge")
CONTROLS={"E0":BASE,"E4":Path("results/native_experts_01/E4")}


def aggregate(root,dest):
    dirs={**CONTROLS,**{f"F{i}":root/f"F{i}" for i in range(7)}}
    dirs["F2b"]=root/"F2b"
    dirs={k:v for k,v in dirs.items() if (v/"summary.json").exists()}
    collect(dict(enumerate(dirs.values(),7)),dest,dict(enumerate(dirs,7)))
    rows=[]
    for tag,folder in dirs.items():
        meta=json.loads((folder/"summary.json").read_text())
        curve=read(folder/"history.csv")
        assert [int(r["epoch"]) for r in curve]==list(range(6))
        assert meta["epoch"]==int(max(curve[1:],key=lambda r:float(r["mean_foreground_iou"]))["epoch"])
        assert meta["sha256"]==digest(folder/f"best.pth")
        if tag.startswith("F"):
            assert all(np.isfinite(float(v)) for r in curve[1:] for v in r.values())
            assert all(digest(folder/f"epoch_{e}.pth") for e in range(6))
        rows.append(dict(model=tag,checkpoint_MB=(folder/"best.pth").stat().st_size/1e6,
                         total_skips=sum(int(r["skipped_batches"]) for r in curve) if tag.startswith("F") else None,
                         **meta))
    save("modelos.csv",rows,dest)
    n=len(rows)
    for filename,count in dict(comparacao=5*n,imagens=1482*n,epocas=30*n,treino=6*n,diferencas=33*n*(n-1)).items():
        assert len(read(dest/f"{filename}.csv"))==count
    return dirs


def load_f(arm,path,stabilize=False):
    net=FamilyF(arm,stabilize=stabilize)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.cuda().eval()


def summarize_map(rows,weights,columns,base,kidney,a,crop,h,w):
    att=torch.nn.functional.interpolate(weights,(h,w),mode="bilinear",align_corners=False)[0].cpu().numpy()
    assert np.allclose(att.sum(0),1,atol=1e-5)
    for c,region in enumerate(("kidney",*CLASSES)):
        mask=(a[crop]==c) if c else kidney[crop]
        if mask.any():
            rows.append(dict(**base,region=region,**dict(zip(columns,att[:,mask].mean(1,dtype=float)))))


@torch.inference_mode()
def verify(dirs,root,dest,aux_audit=None):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    o.set_seed(42)
    cases,inputs,geometry=d.read_native(SOURCE,check_student=False)
    val=[i for g in o.group_cases(cases,"val") for i in g]
    o.write_csv(root/"geometry_reload.csv",geometry)
    assert digest(root/"geometry_reload.csv")==digest(BASE/"geometry.csv")
    paired={r["filename"] for r in read(BASE/"annotations.csv") if int(r["paired"])}
    borders,weights,routes,timing,latencies=[],[],[],[],[]
    for tag,folder in dirs.items():
        arm=int(tag.split("_")[0][1:].removesuffix("b"))
        is_f=tag.startswith("F")
        output=root/"mascaras"/tag
        output.mkdir(parents=True,exist_ok=True)
        epoch=json.loads((folder/"summary.json").read_text())["epoch"]
        scores=data(folder,"val",epoch)
        net=load_f(arm,folder/"best.pth",tag=="F2b") if is_f else load_e(arm,folder/"best.pth")
        assert not net.training
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for step,i in enumerate(val[:3]+val):
            x,_,_=o.collate([inputs[i]])
            h,w=inputs[i].shape[1:]
            torch.cuda.synchronize()
            start=time.perf_counter()
            z=net(x,[(h,w)]) if hasattr(net,"context") else net(x)
            torch.cuda.synchronize()
            ms=(time.perf_counter()-start)*1000
            if step>=3:
                latencies.append(dict(model=tag,filename=cases[i][0]["filename"],h=h,w=w,ms=ms))
        times=[r["ms"] for r in latencies if r["model"]==tag]
        timing.append(dict(model=tag,median_ms=np.median(times),p90_ms=np.percentile(times,90),
                           inference_peak_mib=torch.cuda.max_memory_allocated()/2**20))
        if is_f and arm>=4:
            net.encoder.inspect=True
        for i in val:
            row,_,kidney,a,crop=cases[i]
            name=row["filename"]
            x,_,_=o.collate([inputs[i]])
            h,w=inputs[i].shape[1:]
            if aux_audit and arm in (12,13,14):
                z,aux=net(x,[(h,w)],return_aux=True)
                if name in paired:
                    aux_audit(tag,inputs[i],cases[i],aux)
            else:
                z=net(x,[(h,w)]) if hasattr(net,"context") else net(x)
            pred=d.full_labels(z[0,:,:h,:w].softmax(0),cases[i])
            score=o.pipe.metrics(pred,a)["mean_foreground_iou"]
            assert abs(float(scores[name]["mean_foreground_iou"])-score)<1e-5,(tag,name,score)
            path=output/(name+".png")
            assert cv2.imwrite(str(path),pred.astype("uint8"))
            assert np.array_equal(pred,cv2.imread(str(path),0))
            base=dict(model=tag,filename=name,exam=row["exam_id"])
            refs={"A1_50":a}
            if name in paired:
                refs.update(A1_49=a,A2_49=o.labels(name,2)[0])
            for label,truth in refs.items():
                values=[boundary_f1(pred==c,truth==c) for c in (1,2,3)]
                borders.append(dict(**base,reference=label,mean=np.mean(values),**dict(zip(CLASSES,values))))
            if is_f and arm>=4:
                spatial=net.encoder.scale_weights[:,:,:((h+7)//8),:((w+7)//8)]
                summarize_map(weights,spatial,SCALES,base,kidney,a,crop,h,w)
                if arm>=5:
                    gates=net.encoder.route_weights[:,:,:((h+7)//8),:((w+7)//8)]
                    summarize_map(routes,gates,ROUTES,base,kidney,a,crop,h,w)
        print(timing[-1],flush=True)
        del net
    assert len(latencies)==50*len(dirs) and len(borders)==148*len(dirs)
    save("inferencia.csv",timing,dest)
    save("inferencia_imagens.csv",latencies,dest)
    for name,rows,group,cols in [("bordas",borders,"reference",("mean",*CLASSES)),
                                  ("atencao",weights,"region",SCALES),("roteador",routes,"region",ROUTES)]:
        if rows:
            save(name+"_imagens.csv",rows,dest)
            save(name+".csv",list(means(rows,group,cols)),dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--dest",type=Path,default=DEST)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    selected=aggregate(args.root,args.dest)
    if args.verify:
        assert all(f"F{i}" in selected for i in range(7))
        verify(selected,args.root,args.dest)
