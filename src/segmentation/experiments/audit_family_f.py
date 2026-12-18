"""Measure final CEC contact with the predicted kidney rim on paired validation images."""
from pathlib import Path
import cv2
import numpy as np
from .report_human_consensus import read,save
from .eval_native_experts import means
from .train_family_f import SOURCE,ROOT,o,BASE
from .report_family_f import DEST


def audit():
    rows=[]
    for r in read(BASE/"annotations.csv"):
        if r["split"]!="val" or not int(r["paired"]):
            continue
        name=r["filename"]
        kidney=cv2.imread(str(SOURCE/"val"/name),0)>0
        rim=kidney & (cv2.erode(kidney.astype("uint8"),np.ones((7,7),"uint8"))==0)
        assert rim.any()
        a,b=[o.labels(name,i)[0] for i in (1,2)]
        missing=rim & (a!=3) & (b!=3)
        for tag in ("F4","F5","F6"):
            mask=cv2.imread(str(ROOT/"mascaras"/tag/(name+".png")),0)
            assert mask.shape==a.shape and not mask[~kidney].any()
            cec=mask==3
            rows.append(dict(model=tag,filename=name,exam=r["exam"],reference="paired_49",
                             rim_pixels=int(rim.sum()),cec_pixels=int(cec.sum()),
                             contact_fraction=(cec&rim).sum()/rim.sum(),
                             unsupported_fraction=(cec&missing).sum()/rim.sum(),
                             any_unsupported=int((cec&missing).any())))
    assert len(rows)==147
    save("contato_imagens.csv",rows,DEST)
    save("contato.csv",list(means(rows,"reference",("contact_fraction","unsupported_fraction","any_unsupported"))),DEST)


if __name__=="__main__":
    audit()
