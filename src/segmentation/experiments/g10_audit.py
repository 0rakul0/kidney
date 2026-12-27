"""Audit legacy medulla semantics without inferring Bertin anatomy from geometry."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import cv2
import numpy as np
from . import distill_native_inner as d
from .g5_g6_experiments import readers_for
from .g10_partial_anatomy import partial_targets, VERSION, BACKGROUND, CORTEX, MEDULLA, CEC, PARENCHYMA, UNKNOWN

SOURCE=Path("results/native_capsule_04")
ROOT=Path("results/family_g_19/audit")

def shape_stats(mask):
    n,_,stats,_=cv2.connectedComponentsWithStats(np.asarray(mask,np.uint8),connectivity=8)
    sizes=stats[1:,cv2.CC_STAT_AREA]
    return dict(components=int(n-1),largest_fraction=float(sizes.max()/sizes.sum()) if sizes.size else None)

def panel(image,a,b,allowed,paired):
    def tile(y,colors,title):
        x=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        for value,color in colors.items():
            select=y==value
            x[select]=(.5*x[select]+.5*np.asarray(color)).astype(np.uint8)
        x=cv2.copyMakeBorder(x,30,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
        cv2.putText(x,title,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        return x
    palette={1:(220,210,0),2:(0,215,240),3:(0,125,255)}
    partial={CORTEX:(220,210,0),MEDULLA:(0,215,240),CEC:(0,125,255),PARENCHYMA:(200,80,200),UNKNOWN:(135,135,135)}
    return np.concatenate((tile(a,{},"Original"),tile(a,palette,"A1"),tile(b,palette,"A2" if paired else "A2 incomplete"),
                           tile(allowed,partial,"Partial: magenta = C or M")),axis=1)

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def run(root,previews):
    cases,_,_=d.read_native(SOURCE,check_student=False)
    train=[i for i,c in enumerate(cases) if c[0]["split"]=="train"]
    val=[i for i,c in enumerate(cases) if c[0]["split"]=="val"]
    if len(train)!=234 or len(val)!=50 or len(cases)!=284 or {cases[i][0]["exam_id"] for i in train}&{cases[i][0]["exam_id"] for i in val}:
        raise ValueError("Invalid development split")
    refs,hashes=readers_for(cases)
    root.mkdir(parents=True,exist_ok=False)
    (root/"review_train").mkdir()
    rows=[];review=[]
    for i,(row,img,k,a,crop) in enumerate(cases):
        a,ca,b,cb,paired=refs[i]
        ca,cb=np.asarray(ca,bool),np.asarray(cb,bool)
        allowed=partial_targets(a,ca,b,cb,paired)
        old=partial_targets(a,ca,b,cb,paired,legacy_medulla_ambiguous=False)
        affected=(old==MEDULLA)&(allowed==PARENCHYMA)
        cap=(ca|cb) if paired else ca
        m1,m2=shape_stats(a==2),shape_stats(b==2)
        rec=dict(filename=row["filename"],exam=row["exam_id"],split=row["split"],
                 paired=int(paired),capsule_pixels=int(cap.sum()),
                 agreed_legacy_medulla=int(((a==2)&(b==2)&ca&cb).sum()) if paired else 0,
                 legacy_medulla_relaxed=int(affected.sum()),
                 partial_parenchyma=int((allowed==PARENCHYMA).sum()),
                 cortex_retained=int((allowed==CORTEX).sum()),
                 cec_retained=int((allowed==CEC).sum()),
                 unknown_inside=int(((allowed==UNKNOWN)&cap).sum()),
                 medulla_components_a1=m1["components"],medulla_largest_fraction_a1=m1["largest_fraction"],
                 medulla_components_a2=m2["components"] if paired else None,
                 medulla_largest_fraction_a2=m2["largest_fraction"] if paired else None,
                 partial_sha256=digest(allowed))
        rows.append(rec)
        if i in train and affected.any():
            review.append(dict(**rec,index=i,priority_fraction=float(affected.sum()/max(1,cap.sum()))))
    # Priority is workload triage by area of ambiguous labels, not evidence of Bertin columns.
    review.sort(key=lambda r:(-r["priority_fraction"],r["filename"]))
    for r in review[:previews]:
        i=r["index"]
        row,img,k,_,crop=cases[i]
        a,ca,b,cb,paired=refs[i]
        allowed=partial_targets(a,ca,b,cb,paired)
        path=root/"review_train"/(f"{i:04d}_comparison.png")
        if not cv2.imwrite(str(path),panel(img,a,b,allowed,paired)):
            raise OSError("Preview export failed")
        r["preview"]=path.name
    for r in review:
        r.setdefault("preview","")
    o=d.oof
    o.write_csv(root/"audit.csv",rows)
    if review:
        o.write_csv(root/"review_queue_train.csv",review)
    (root/"protocol.json").write_text(json.dumps(dict(version=VERSION,test_access=False,training_only_previews=True,
        assumption="possible legacy medulla conflation, not verified anatomy",
        allowed_codes={"unknown":UNKNOWN,"background":BACKGROUND,"cortex":CORTEX,"medulla":MEDULLA,"cec":CEC,"parenchyma":PARENCHYMA},
        folds_sha256=d.digest(SOURCE/"folds.csv"),reader_hashes=hashes,
        code_sha256={n:d.digest(Path(__file__).with_name(n)) for n in ("g10_audit.py","g10_partial_anatomy.py")}),indent=2))
    with ZipFile(root/"G10_auditoria.zip","w",ZIP_DEFLATED) as z:
        for path in sorted(root.iterdir()):
            if path.suffix in (".csv",".json"):
                z.write(path,path.name)
    print("Audit:",root/"G10_auditoria.zip","| Local review panels:",root/"review_train",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--previews",type=int,default=25)
    a=p.parse_args()
    if a.previews<0:
        p.error("Expected nonnegative number of previews")
    run(a.root,a.previews)

if __name__=="__main__":
    main()
