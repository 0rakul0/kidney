"""A3 manual review; original reader masks are read-only.

Run from repository root. Only development training cases are exposed.
Keys: 0 background, 1 cortex, 2 medulla, 3 CEC, +/- brush,
u undo, v overlay, a compare A1, b compare A2, r discard edits,
s save approved, n/p navigate, q quit.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("annotations/a3")

def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def review_path(root, name):
    if not name or name in (".","..") or Path(name).name != name or "/" in name or chr(92) in name:
        raise ValueError("Invalid filename")
    return root / (name + ".npz")

def save_review(root, name, image, original, edited, reviewer):
    if edited.shape != image.shape or original.shape != image.shape:
        raise ValueError("Shape mismatch")
    if not np.isin(edited, (0,1,2,3)).all() or not reviewer.strip():
        raise ValueError("Invalid labels or reviewer")
    root.mkdir(parents=True, exist_ok=True)
    path = review_path(root, name)
    if path.exists():
        import uuid
        archive = root / "history" / name
        archive.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(path, archive / (uuid.uuid4().hex + ".npz"))
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, labels=edited.astype(np.uint8),
            metadata=json.dumps(dict(filename=name, reviewer=reviewer, approved=True,
            reviewed_at=datetime.now(timezone.utc).isoformat(),
            image_sha256=digest(image), original_sha256=digest(original), split="train",
            edited_sha256=digest(edited.astype(np.uint8)))))
    temp.replace(path)

def load_review(root, name, image, original):
    path = review_path(root, name)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        y = data["labels"]
        meta = json.loads(str(data["metadata"]))
    if (meta.get("filename") != name or meta.get("split") != "train"
        or meta.get("approved") is not True or meta.get("image_sha256") != digest(image)
        or meta.get("original_sha256") != digest(original) or y.shape != image.shape
        or y.dtype != np.uint8 or not np.isin(y,(0,1,2,3)).all()
        or meta.get("edited_sha256") != digest(y)):
        raise ValueError("Invalid or stale A3 annotation: " + name)
    return y.copy()

def main():
    from . import train_oof_resolutions as o
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewer", default="A3")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    rows = [r for r in o.read_csv(Path("results/native_capsule_04/folds.csv")) if r["split"]=="train"]
    if not rows:
        raise ValueError("No training cases")
    colors = np.array([[0,0,0],[40,220,40],[220,120,30],[30,180,240]],np.uint8)
    index = 0
    while 0 <= index < len(rows):
        name = rows[index]["filename"]
        image = o.pipe.read_gray(o.FULL/"images"/name)
        original, capsule, _ = o.labels(name)
        other = o.labels(name,2)[0]
        if image.shape!=original.shape or other.shape!=image.shape:
            raise ValueError("Invalid native annotation geometry: "+name)
        prior = load_review(args.root,name,image,original)
        y = original.copy() if prior is None else prior
        state = dict(label=1, radius=8, overlay=True, drawing=False, dirty=False, last=None)
        initial = y.copy()
        comparison = None
        undo = []
        window = "A3 manual review"
        cv2.namedWindow(window,cv2.WINDOW_NORMAL)
        def mouse(event,x,z,flags,param):
            if comparison is not None:
                return
            if event==cv2.EVENT_LBUTTONDOWN:
                undo.append(y.copy())
                if len(undo)>20: undo.pop(0)
                state.update(drawing=True,dirty=True,last=(x,z))
            if state["drawing"] and event in (cv2.EVENT_LBUTTONDOWN,cv2.EVENT_MOUSEMOVE,cv2.EVENT_LBUTTONUP):
                cv2.line(y,state["last"],(x,z),state["label"],2*state["radius"])
                cv2.circle(y,(x,z),state["radius"],state["label"],-1)
                state["last"]=(x,z)
            if event==cv2.EVENT_LBUTTONUP:
                state["drawing"]=False
        cv2.setMouseCallback(window,mouse)
        while True:
            view=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
            if state["overlay"]:
                shown = original if comparison=="A1" else other if comparison=="A2" else y
                mask=shown>0
                view[mask]=cv2.addWeighted(view,.55,colors[shown],.45,0)[mask]
            cv2.putText(view,f"{index+1}/{len(rows)} {name} {comparison or 'A3'} class={state['label']} brush={state['radius']} {'UNSAVED' if state['dirty'] else ''}",(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            cv2.imshow(window,view)
            key=cv2.waitKey(30)&255
            if key in (48,49,50,51): state["label"]=key-48
            elif key in (43,61): state["radius"]=min(100,state["radius"]+2)
            elif key==45: state["radius"]=max(1,state["radius"]-2)
            elif key==ord("v"): state["overlay"]=not state["overlay"]
            elif key==ord("a"): comparison=None if comparison=="A1" else "A1"
            elif key==ord("b"): comparison=None if comparison=="A2" else "A2"
            elif key==ord("r"): y[:]=initial; undo.clear(); state["dirty"]=False
            elif key==ord("u") and undo: y[:]=undo.pop(); state["dirty"]=not np.array_equal(y,initial)
            elif key==ord("s"):
                save_review(args.root,name,image,original,y,args.reviewer)
                initial=y.copy()
                undo.clear()
                state["dirty"]=False
            elif key in (ord("n"),ord("p"),ord("q")):
                if state["dirty"]:
                    print("Save with s, or discard edits with r before leaving.",flush=True)
                    continue
                if key==ord("q"):
                    cv2.destroyAllWindows()
                    return
                index=max(0,index-1) if key==ord("p") else index+1
                break
    cv2.destroyAllWindows()

if __name__=="__main__":
    main()
