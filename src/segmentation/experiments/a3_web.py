"""Bridge the existing Curadoria Web to G7c with a train-only A3 session.

Run from the repository root. No model inference or validation/test images
are needed. The A1/A2 agreement initialization makes this an assisted review, not an
independent third annotation.
"""
import argparse
import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from .a3_review import save_review, load_review, digest
from .a3_consensus import converge, unresolved, panel

SESSION=Path("annotations/a3_consensus_session")
OUTPUT=Path("annotations/a3_consensus")
VERSION="A1_A2_agreement_v1"
FOLDS=Path("results/native_capsule_04/folds.csv")
LAYERS=("rim","cortex","medulla","central_echo_complex")
FIELDS=("mascara_rim_visual","mascara_cortex_visual","mascara_medulla_visual","mascara_central_echo_complex_visual")

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source_rows():
    from . import train_oof_resolutions as o
    protocol=json.loads(FOLDS.with_name("protocol.json").read_text())
    if file_hash(FOLDS)!=protocol["sha256"]["folds.csv"]:
        raise ValueError("Changed training folds")
    rows=o.read_csv(FOLDS)
    train=[r for r in rows if r["split"]=="train"]
    if len(train)!=234 or len({r["filename"] for r in train})!=234:
        raise ValueError("Expected fixed 234-image training cohort")
    if {r["exam_id"] for r in train}&{r["exam_id"] for r in rows if r["split"]!="train"}:
        raise ValueError("Exam leakage")
    for r in train:
        name=r["filename"]
        if Path(name).name!=name or "/" in name or chr(92) in name:
            raise ValueError("Invalid source filename")
        path=o.FULL/"images"/name
        image=o.pipe.read_gray(path)
        original,cap,_=o.labels(name)
        if image.shape!=original.shape or image.shape!=cap.shape:
            raise ValueError("Native shape mismatch: "+name)
        if digest(image)!=r["full_sha256"]:
            raise ValueError("Changed original image: "+name)
        image_id="a3__"+hashlib.sha256(name.encode()).hexdigest()[:24]
        b,cb,_=o.labels(name,2)
        yield r,image_id,path,image,original,cap,b,cb

def write_mask(path,mask):
    if not cv2.imwrite(str(path),mask.astype(np.uint8)*255):
        raise OSError("Cannot write "+str(path))

def prepare(session):
    session=Path(session).resolve()
    manifest=session/"manifest.csv"
    if manifest.exists():
        expected=json.loads((session/"source.json").read_text())
        if (expected.get("initialization")!=VERSION or expected["folds_sha256"]!=file_hash(FOLDS)
            or expected["manifest_sha256"]!=file_hash(manifest)):
            raise ValueError("Existing A3 session provenance mismatch")
        print("Existing A3 session:",session,flush=True)
        return manifest
    if session.exists() and any(session.iterdir()):
        raise ValueError("Incomplete A3 session; choose a new --session")
    session.mkdir(parents=True,exist_ok=True)
    rows=[]
    for r,image_id,path,image,original,cap,b,cb in source_rows():
        item=session/"initial"/image_id
        item.mkdir(parents=True,exist_ok=False)
        agreed,candidate,disputed,paired=converge(original,cap,b,cb)
        masks=[candidate,*[agreed==c for c in (1,2,3)]]
        comparison=item/"comparison.png"
        if not cv2.imwrite(str(comparison),panel(image,original,b,agreed,disputed,paired)):
            raise OSError("Cannot write comparison")
        row=dict(image_id=image_id,origem_visual="A3_KidneyUS_train",imagem_visual=str(path.resolve()),
                 filename=r["filename"],exam_id=r["exam_id"],split="train",
                 image_sha256=digest(image),original_sha256=digest(original),capsule_sha256=digest(cap),
                 a2_sha256=digest(b),capsule_a2_sha256=digest(cb),paired=int(paired),
                 disputed_pixels=int(disputed.sum()),candidate_pixels=int(candidate.sum()),
                 comparison_path=str(comparison),comparison_sha256=file_hash(comparison))
        for layer,field,mask in zip(LAYERS,FIELDS,masks):
            target=item/(layer+".png")
            write_mask(target,mask)
            row[field]=str(target)
            row[field+"_sha256"]=file_hash(target)
        rows.append(row)
    with manifest.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (session/"source.json").write_text(json.dumps(dict(folds_sha256=file_hash(FOLDS),
        manifest_sha256=file_hash(manifest),count=len(rows),initialization=VERSION,test_access=False),indent=2))
    print("A3 training cases:",len(rows),flush=True)
    return manifest

def approved_labels(image_id,record,image,review,edits,session,disputed):
    if not review or any(review["status_"+layer]!="aceita" for layer in LAYERS):
        return None
    masks=[]
    for layer,field in zip(LAYERS,FIELDS):
        edit=edits.get(layer)
        if edit:
            if edit["approval_status"]!="aprovada":
                raise ValueError("Unapproved correction: "+image_id+" "+layer)
            path=Path(edit["mask_path"]).resolve()
            if not path.is_relative_to(session/"mascaras_corrigidas"):
                raise ValueError("Unexpected correction path")
        else:
            path=Path(record[field])
            if file_hash(path)!=record[field+"_sha256"]:
                raise ValueError("Changed initial mask: "+image_id)
        mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape!=image.shape:
            raise ValueError("Invalid mask geometry: "+image_id+" "+layer)
        if not np.isin(mask,(0,255)).all():
            raise ValueError("Mask is not binary: "+image_id+" "+layer)
        masks.append(mask>0)
    cap,*parts=masks
    stack=np.stack(parts)
    if not cap.any() or not all(p.any() for p in parts):
        raise ValueError("Empty anatomical class: "+image_id)
    if np.any(stack.sum(0)>1):
        raise ValueError("Overlapping anatomical classes; correct in web UI: "+image_id)
    if np.any(stack.any(0)&~cap):
        raise ValueError("Intrarenal mask outside approved capsule: "+image_id)
    labels=np.zeros(image.shape,np.uint8)
    for c,part in enumerate(parts,1):
        labels[part]=c
    remaining=unresolved(labels,cap,disputed)
    if remaining.any():
        raise ValueError(f"{image_id}: {int(remaining.sum())} disputed pixels still unlabeled inside approved capsule")
    return labels

def export(session,output,reviewer):
    session=Path(session).resolve()
    output=Path(output)
    manifest=prepare(session)
    with manifest.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    mapping={r["image_id"]:r for r in rows}
    if len(mapping)!=234:
        raise ValueError("Unexpected A3 manifest count")
    db=session/"curadoria.sqlite3"
    if not db.is_file():
        raise FileNotFoundError("Open Curadoria Web and save reviews first")
    approved=[]; errors=[]
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
        conn.row_factory=sqlite3.Row
        reviews={r["image_id"]:dict(r) for r in conn.execute("SELECT * FROM reviews WHERE reviewer=?",(reviewer,))}
        edits={}
        for r in conn.execute("SELECT * FROM mask_edits WHERE reviewer=?",(reviewer,)):
            edits.setdefault(r["image_id"],{})[r["layer"]]=dict(r)
        for r,image_id,_,image,original,cap,b,cb in source_rows():
            record=mapping[image_id]
            if (record["filename"]!=r["filename"] or record["image_sha256"]!=digest(image)
                or record["original_sha256"]!=digest(original) or record["capsule_sha256"]!=digest(cap)
                or record["a2_sha256"]!=digest(b) or record["capsule_a2_sha256"]!=digest(cb)):
                raise ValueError("Source mismatch: "+image_id)
            try:
                _,_,disputed,paired=converge(original,cap,b,cb)
                if int(record["paired"])!=int(paired) or int(record["disputed_pixels"])!=int(disputed.sum()):
                    raise ValueError("Consensus provenance mismatch: "+image_id)
                y=approved_labels(image_id,record,image,reviews.get(image_id),edits.get(image_id,{}),session,disputed)
                if y is not None:
                    approved.append((r["filename"],image,original,y))
            except (ValueError,OSError) as error:
                errors.append(str(error))
    if errors:
        raise ValueError("Resolve these approved-case errors before export:\n"+"\n".join(errors))
    if not approved:
        raise ValueError("No case with all four layers accepted")
    names={name+".npz" for name,_,_,_ in approved}
    if output.exists() and {p.name for p in output.glob("*.npz")}-names:
        raise ValueError("Prior export contains cases no longer approved; choose a new --output")
    for name,image,original,y in approved:
        existing=load_review(output,name,image,original)
        if existing is None or not np.array_equal(existing,y):
            save_review(output,name,image,original,y,reviewer)
    (output/"consensus_manifest.json").write_text(json.dumps(dict(initialization=VERSION,
        reviewer=reviewer,folds_sha256=file_hash(FOLDS),source_manifest_sha256=file_hash(manifest),
        approved=[dict(filename=name,labels_sha256=digest(y)) for name,_,_,y in approved]),indent=2))
    print(f"A3 exported: {len(approved)}/234 -> {output}",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","serve","export"),default="serve",nargs="?")
    p.add_argument("--session",type=Path,default=SESSION)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--reviewer",default="A3")
    p.add_argument("--port",type=int,default=8766)
    a=p.parse_args()
    if a.action=="export":
        export(a.session,a.output,a.reviewer)
    else:
        manifest=prepare(a.session)
        if a.action=="serve":
            session=a.session.resolve()
            subprocess.run([sys.executable,"curadoria_web/app.py","--manifest",str(manifest),
                "--database",str(session/"curadoria.sqlite3"),"--cache-dir",str(session/"overlay_cache"),
                "--host","127.0.0.1","--port",str(a.port)],check=True)

if __name__=="__main__":
    main()
