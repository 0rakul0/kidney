"""Export native cortical probabilities and verify every segmentation against the prior audit."""
import json
import cv2
import torch
import numpy as np
from pathlib import Path
from .report_f11_f14 import RUNS,ROOT,SEEDS
from .report_family_f import load_f,d,o,SOURCE,digest,read,save

OUT=Path("results/cortex_agreement_01")
DOC=Path("docs/experimentos/concordancia_f5_f8")


@torch.inference_mode()
def export():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    o.set_seed(42)
    OUT.mkdir(exist_ok=True,parents=True)
    cases,inputs,geometry=d.read_native(SOURCE,check_student=False)
    o.write_csv(OUT/"geometry.csv",geometry)
    val=[i for g in o.group_cases(cases,"val") for i in g]
    assert len(val)==50
    records=[]
    for arm in (5,8):
        for seed in SEEDS:
            tag=f"F{arm}_s{seed}"
            folder=RUNS[tag]
            meta=json.loads((folder/"summary.json").read_text())
            assert digest(folder/"best.pth")==meta["sha256"]
            assert digest(OUT/"geometry.csv")==digest(folder/"geometry.csv")
            net=load_f(arm,folder/"best.pth")
            dest=OUT/tag
            dest.mkdir(exist_ok=True)
            for i in val:
                row,img,kidney,a,crop=cases[i]
                name=row["filename"]
                x,_,_=o.collate([inputs[i]])
                h,w=inputs[i].shape[1:]
                p=net(x,[(h,w)])[0,:,:h,:w].softmax(0)
                assert torch.isfinite(p).all()
                labels=d.full_labels(p,cases[i])
                assert np.array_equal(labels,cv2.imread(str(ROOT/"mascaras"/tag/(name+".png")),0))
                prob=p[1].cpu().numpy()
                prob[~kidney[crop]]=0
                path=dest/(name+".npy")
                np.save(path,prob)
                records.append(dict(model=tag,filename=name,exam=row["exam_id"],epoch=meta["epoch"],
                    height=img.shape[0],width=img.shape[1],y=crop[0].start,x=crop[1].start,h=h,w=w,
                    checkpoint_sha256=meta["sha256"],prob_sha256=digest(path)))
            print(tag,"verified",flush=True)
            del net
    save("probabilidades.csv",records,OUT)


if __name__=="__main__":
    export()
