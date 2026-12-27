"""Independent anatomy annotation pilot. Never read A1/A2 labels or renal model predictions."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from datetime import datetime, timezone
import cv2
import numpy as np

ROOT=Path("annotations/independent_anatomy")
FOLDS=Path("results/native_capsule_04/folds.csv")
VERSION="independent_anatomy_v1"
CLASSES={"cortex_peripheral":1,"bertin":2,"pyramids":3,"cec":4,
         "parenchyma_unresolved":5,"cortex_unspecified":6}
LANDMARKS=("pole_1","pole_2","hilum")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")

def rasterize(polygons,shape):
    out=np.zeros(shape,np.uint8)
    if not isinstance(polygons,list):
        raise ValueError("Expected polygon list")
    for polygon in polygons:
        pts=np.asarray(polygon,dtype=np.float64)
        if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<3 or not np.isfinite(pts).all():
            raise ValueError("Invalid polygon")
        if (pts<0).any() or (pts[:,0]>shape[1]-1).any() or (pts[:,1]>shape[0]-1).any():
            raise ValueError("Polygon outside native image")
        pts=np.rint(pts).astype(np.int32)
        if cv2.contourArea(pts)<=0:
            raise ValueError("Degenerate polygon")
        cv2.fillPoly(out,[pts],1)
    return out.astype(bool)

def prepare(root,count,seed=42):
    # Reuse only the split manifest and raw image reader, never labels/preprocess.
    from . import train_oof_resolutions as o
    protocol=json.loads(FOLDS.with_name("protocol.json").read_text())
    if sha(FOLDS)!=protocol["sha256"]["folds.csv"]:
        raise ValueError("Changed split manifest")
    rows=o.read_csv(FOLDS)
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="val"]
    if len(train)!=234 or len(val)!=50 or len(rows)!=284 or {r["exam_id"] for r in train}&{r["exam_id"] for r in val}:
        raise ValueError("Unexpected partition or exam overlap")
    if not 1<=count<=len(train):
        raise ValueError("Invalid pilot size")
    groups={}
    for r in sorted(train,key=lambda r:r["filename"]):
        groups.setdefault(r["exam_id"],[]).append(r)
    rng=random.Random(seed)
    exams=sorted(groups)
    rng.shuffle(exams)
    # One image per exam in the first pass; larger sessions may include more.
    order=[]
    for exam in exams:
        rng.shuffle(groups[exam])
    while any(groups.values()):
        for exam in exams:
            if groups[exam]:
                order.append(groups[exam].pop())
    root.mkdir(parents=True,exist_ok=False)
    for folder in ("images","proposals","reviews"):
        (root/folder).mkdir()
    records=[]
    for r in order[:count]:
        name=r["filename"]
        if Path(name).name!=name or "/" in name or chr(92) in name:
            raise ValueError("Unsafe filename")
        img=o.pipe.read_gray(o.FULL/"images"/name)
        if digest(img)!=r["full_sha256"]:
            raise ValueError("Original image hash differs: "+name)
        key="anat_"+hashlib.sha256(name.encode()).hexdigest()[:20]
        path=root/"images"/(key+".png")
        if not cv2.imwrite(str(path),img):
            raise OSError("Cannot write native image")
        rec=dict(id=key,filename=name,exam=r["exam_id"],split="train",fold=int(r["held_out_fold"]),
            height=img.shape[0],width=img.shape[1],image_sha256=digest(img),png_sha256=sha(path))
        records.append(rec)
        write_json(root/"proposals"/(key+".json"),dict(version=VERSION,id=key,image_sha256=digest(img),
            status="proposal",source="unassigned",rim=[],regions={n:[] for n in CLASSES},
            landmarks={n:None for n in LANDMARKS},notes=""))
    write_json(root/"manifest.json",dict(version=VERSION,seed=seed,folds_sha256=sha(FOLDS),
        legacy_labels_used=False,legacy_predictions_used=False,test_access=False,records=records))
    print("Prepared independent training pilot:",len(records),root,flush=True)

def validate_review(record,review):
    if review.get("version")!=VERSION or review.get("id")!=record["id"] or review.get("image_sha256")!=record["image_sha256"]:
        raise ValueError("Review provenance mismatch")
    if review.get("status")!="reviewed_for_research" or not str(review.get("reviewer","")).strip():
        raise ValueError("Explicit human research review required")
    if review.get("source") not in ("human_independent","ai_assisted_independent"):
        raise ValueError("Invalid annotation source")
    if review.get("legacy_reference_used") is not False:
        raise ValueError("Legacy masks/predictions are excluded")
    shape=(record["height"],record["width"])
    rim=rasterize(review["rim"],shape)
    if not rim.any():
        raise ValueError("Empty reviewed rim")
    if set(review["regions"])!=set(CLASSES):
        raise ValueError("Expected all region keys; empty polygons allowed")
    labels=np.zeros(shape,np.uint8)
    labels[rim]=255
    occupied=np.zeros(shape,bool)
    for name,code in CLASSES.items():
        part=rasterize(review["regions"][name],shape)
        if np.any(part&~rim) or np.any(part&occupied):
            raise ValueError("Region overlap or outside rim: "+name)
        labels[part]=code
        occupied|=part
    landmarks=review.get("landmarks",{})
    if set(landmarks)!=set(LANDMARKS):
        raise ValueError("Expected landmark keys")
    for name,point in landmarks.items():
        if point is None:
            continue
        xy=np.asarray(point,dtype=float)
        if xy.shape!=(2,) or not np.isfinite(xy).all() or (xy<0).any() or xy[0]>shape[1]-1 or xy[1]>shape[0]-1:
            raise ValueError("Invalid landmark: "+name)
    # No unmarked internal pixel becomes background or cortex.
    allowed=np.zeros(shape,np.uint8)
    allowed[~rim]=1
    allowed[np.isin(labels,(1,2,6))]=2
    allowed[labels==3]=4
    allowed[labels==4]=8
    allowed[labels==5]=6
    return rim,labels,allowed

def export(root,output):
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("version")!=VERSION or manifest.get("legacy_labels_used") is not False or manifest.get("legacy_predictions_used") is not False or manifest.get("test_access") is not False or manifest["folds_sha256"]!=sha(FOLDS):
        raise ValueError("Invalid session manifest")
    with FOLDS.open(encoding="utf-8-sig",newline="") as f:
        source={r["filename"]:r for r in csv.DictReader(f)}
    records=manifest["records"]
    if len({r["id"] for r in records})!=len(records):
        raise ValueError("Duplicate case id")
    checked=[]
    for rec in records:
        row=source.get(rec["filename"],{})
        expected="anat_"+hashlib.sha256(rec["filename"].encode()).hexdigest()[:20]
        if rec["id"]!=expected or row.get("split")!="train" or row.get("exam_id")!=rec["exam"] or row.get("full_sha256")!=rec["image_sha256"] or int(row["held_out_fold"])!=rec["fold"]:
            raise ValueError("Source case mismatch")
        image_path=root/"images"/(rec["id"]+".png")
        img=cv2.imread(str(image_path),cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape!=(rec["height"],rec["width"]) or digest(img)!=rec["image_sha256"] or sha(image_path)!=rec["png_sha256"]:
            raise ValueError("Native image changed")
        path=root/"reviews"/(rec["id"]+".json")
        if not path.is_file():
            continue
        review=json.loads(path.read_text(encoding="utf-8"))
        rim,labels,allowed=validate_review(rec,review)
        checked.append((rec,review,rim,labels,allowed,sha(path)))
    if not checked:
        raise ValueError("No independently reviewed cases")
    output.mkdir(parents=True,exist_ok=False)
    items=[]
    for rec,review,rim,labels,allowed,review_hash in checked:
        path=output/(rec["id"]+".npz")
        np.savez_compressed(path,rim=rim.astype(np.uint8),anatomy=labels,allowed=allowed)
        items.append(dict(**rec,review=review,review_sha256=review_hash,mask_sha256=sha(path),
            unknown_inside=int((labels==255).sum()),class_pixels={n:int((labels==c).sum()) for n,c in CLASSES.items()}))
    write_json(output/"manifest.json",dict(version=VERSION,source_manifest_sha256=sha(root/"manifest.json"),
        folds_sha256=sha(FOLDS),legacy_labels_used=False,legacy_predictions_used=False,test_access=False,
        clinical_validation=False,exported_at=datetime.now(timezone.utc).isoformat(),records=items))
    print("Exported independent research reviews:",len(items),output,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","export"))
    p.add_argument("--root",type=Path,default=ROOT/"pilot10")
    p.add_argument("--count",type=int,default=10)
    p.add_argument("--output",type=Path,default=ROOT/"reviewed_v1")
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.root,a.count)
    else:
        export(a.root,a.output)

if __name__=="__main__":
    main()
