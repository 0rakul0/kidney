"""Offline review of aligned probability fields. Thumbnails are display-only."""
import base64
import json
import cv2
import numpy as np
from pathlib import Path
from .export_cortex_probabilities import OUT,DOC,o,SOURCE
from .summarize_cortex_agreement import read,save,estimate

def selected(score,roi,fraction):
    values=score[roi]
    n=len(values)
    k=n-int(np.ceil(fraction*n))
    t=np.partition(values,k)[k]
    high=(score>t)&roi
    tied=(score==t)&roi
    return high.astype(float)+tied*((fraction*n-high.sum())/tied.sum())


def build():
    rows=[]
    data=[]
    cv2.setNumThreads(1)
    for r in read("revisao").itertuples():
        a,ca,_=o.labels(r.filename,1)
        b,cb,_=o.labels(r.filename,2)
        k=o.pipe.read_gray(SOURCE/"val"/r.filename)>0
        gray=o.pipe.read_gray(o.FULL/"images"/r.filename)
        with np.load(OUT/"maps"/(r.case+".npz")) as z:
            reg=ca|cb
            disputed=z["dispute"]
            assert np.array_equal(disputed,(a==1)^(b==1))
            ys,xs=np.where(reg|k)
            box=np.s_[max(ys.min()-8,0):ys.max()+9,max(xs.min()-8,0):xs.max()+9]
            lab=(a==1).astype("uint8")+2*(b==1)+4*k+8*reg
            packed=[gray[box],lab[box]]
            for m in ("F5","F8"):
                h=z[m+"_entropy"]
                err=z[m+"_error"].astype(float)/3
                packed.extend([np.rint(h[box]*255),np.rint(err[box]*3),np.rint(z[m+"_mean"][box]*255)])
                for fraction in (.1,.2,.3):
                    chosen=selected(h,k,fraction)
                    assert np.isclose(chosen.sum(),fraction*k.sum())
                    rows.append(dict(case=r.case,exam=r.exam,model=m,fraction=fraction,
                        covered_errors=(chosen*err).sum()/err.sum(),
                        covered_disputes=(chosen*disputed).sum()/disputed.sum() if disputed.any() else np.nan,
                        covered_renal_area=(chosen*reg).sum()/reg.sum()))
            field=np.vstack(packed).astype("uint8")
            ok,png=cv2.imencode(".png",field)
            assert ok and np.array_equal(field,cv2.imdecode(png,0))
            data.append(dict(id=r.case,human=r.human,f5=r.F5_iou,f8=r.F8_iou,coverage=r.coverage,
                             error=r.joint_error,img=base64.b64encode(png).decode()))
    save("triagem",rows)
    summary=[]
    for (m,fraction),t in read("triagem").groupby(["model","fraction"]):
        for k in ["covered_errors","covered_disputes","covered_renal_area"]:
            summary.append(dict(model=m,fraction=fraction,metric=k,**estimate(t[k],t.exam)))
    save("triagem_resumo",summary)
    template=Path(__file__).with_name("cortex_review.html").read_text(encoding="utf-8")
    (DOC/"atlas.html").write_text(template.replace("__FIELDS__",json.dumps(data)),encoding="utf-8")


if __name__=="__main__":
    build()
