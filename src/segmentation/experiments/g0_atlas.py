"""Offline clinical research viewer of measured G0 changes."""
import json
import base64
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from .g0_manual import cases,SEEDS,OUT,DOC,o
from .summarize_cortex_agreement import weights

def build():
    cv2.setNumThreads(1)
    tab=pd.read_csv(DOC/"revisao.csv")
    idx=tab.set_index(["case","model"])
    boot=[]
    for mode in ("pred","votes","A1","A2","strict","delta"):
        f=tab.pivot(index=["case","exam"],columns="model",values=mode)
        diff=f.F5-f.F8
        lo,hi=np.quantile(weights(f.index.get_level_values("exam"))@diff.to_numpy(),[.025,.975])
        boot.append(dict(contrast="F5_minus_F8",metric="cortex_iou",mode=mode,
                         delta=diff.mean(),p025=lo,p975=hi))
    pd.DataFrame(boot).to_csv(DOC/"entre_modelos.csv",index=False)
    atlas=[]
    for base,img,a,b,masks,votes in cases():
        key=base["case"]
        y,x=np.where(masks["pred"]|masks["votes"])
        box=np.s_[max(y.min()-12,0):y.max()+13,max(x.min()-12,0):x.max()+13]
        field=[img[box],(a[box]==1).astype("uint8")+2*(b[box]==1)+4*masks["pred"][box]+8*masks["votes"][box]]
        info=dict(id=key,cov=idx.loc[key,"F5"].coverage)
        for model in ("F5","F8"):
            info[model]=[idx.loc[key,model]["pred"],idx.loc[key,model]["votes"]]
            for mode in ("pred","votes"):
                field.append(sum((o.pipe.read_gray(OUT/f"{model}_s{s}"/mode/(key+".png"))[box]==1)
                                  for s in SEEDS))
        matrix=np.vstack(field).astype("uint8")
        ok,buf=cv2.imencode(".png",matrix)
        assert ok and np.array_equal(cv2.imdecode(buf,0),matrix)
        info["image"]=base64.b64encode(buf).decode()
        atlas.append(info)
    atlas.sort(key=lambda r:r["cov"])
    template=Path(__file__).with_name("g0_atlas.html").read_text(encoding="utf-8")
    (DOC/"atlas.html").write_text(template.replace("__CASES__",json.dumps(atlas)),encoding="utf-8")

if __name__=="__main__":
    build()
