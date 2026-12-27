"""Cache cross-fitted Multi-Atlas maps, evaluate with the original F metrics."""
import json
import time
from pathlib import Path
import numpy as np
import torch
import cv2
from . import anatomical_multiatlas as ma
from .anatomical_fusion import geometry, pack_guides
from .a3_consensus import converge
from .g1_g2_atlas import sha, SOURCE
from . import distill_native_inner as d
from . import human_consensus as human

o = d.oof


def consensus_library(cases,train):
    """A3 agreement only. Missing A2 is not treated as agreement."""
    library,manifest=[],[]
    for i in train:
        row,img,k,a,crop=cases[i]
        if row["split"]!="train":
            raise ValueError("Nontraining donor")
        a1,ca,_=o.labels(row["filename"],1)
        b,cb,_=o.labels(row["filename"],2)
        if not np.array_equal(a,a1):
            raise ValueError("A1 mismatch")
        labels,_,disputed,paired=converge(a,ca,b,cb)
        y=np.where(k,labels,0).astype(np.uint8)[crop]
        donor=ma.make_donor(row["filename"],row["exam_id"],int(row["held_out_fold"]),
            img[crop],k[crop],(y,)) if paired else None
        manifest.append(dict(filename=row["filename"],exam=row["exam_id"],
            fold=int(row["held_out_fold"]),paired=int(paired),eligible=donor is not None,
            image_sha256=sha(img[crop]),capsule_sha256=sha(k[crop]),
            reader1_sha256=sha(a),reader2_sha256=sha(b),
            capsule_a_sha256=sha(ca),capsule_b_sha256=sha(cb),
            consensus_sha256=sha(y),disputed_pixels=int(disputed.sum()),
            **{f"known_class_{c}":int((y==c).sum()) for c in (1,2,3)}))
        if donor is not None:
            library.append(donor)
    if not library:
        raise ValueError("No eligible A3 donors")
    return library,manifest


def prepare_guides(root, cases, inputs, k=3, deformable=True):
    """One training-only library, exclude exam AND fold for training queries.

    Validation queries use the full training donor library. The image used
    for retrieval is raw (before CLAHE), exactly as in G1b/G2b.
    """
    train = [i for i,c in enumerate(cases) if c[0]["split"] == "train"]
    val = [i for i,c in enumerate(cases) if c[0]["split"] == "val"]
    if len(train) != 234 or len(val) != 50 or len(cases) != len(train)+len(val):
        raise ValueError("Unexpected original train/validation partition")
    train_exams = {cases[i][0]["exam_id"] for i in train}
    val_exams = {cases[i][0]["exam_id"] for i in val}
    if train_exams & val_exams:
        raise ValueError("Shared training/validation exam")
    folds = {}
    for i in train:
        row = cases[i][0]
        fold = int(row["held_out_fold"])
        if folds.setdefault(row["exam_id"], fold) != fold:
            raise ValueError("Training exam crosses folds")
    library, manifest = consensus_library(cases, train)
    source = Path(__file__).parent
    protocol = dict(k=k, deformable=deformable, train_only=True, test_access=False,
                    atlas_reference='A3_strict_agreement_paired_only',
                    source_sha256=d.digest(SOURCE/"folds.csv"),
                    code={name:d.digest(source/name) for name in
                          ("anatomical_multiatlas.py", "anatomical_atlas.py",
                           "anatomical_fusion.py", "a3_consensus.py", Path(__file__).name)},
                    library=manifest,
                    queries=[dict(index=i, filename=c[0]["filename"], exam=c[0]["exam_id"],
                                  split=c[0]["split"], fold=int(c[0]["held_out_fold"]),
                                  image_sha256=sha(c[1][c[4]]),
                                  capsule_sha256=sha(c[2][c[4]]))
                             for i,c in enumerate(cases)])
    folder = root / ("guides_k%d_%s" % (k, "deform" if deformable else "affine"))
    if folder.exists():
        saved = json.loads((folder/"protocol.json").read_text(encoding="utf-8"))
        if saved["protocol"] != protocol:
            raise ValueError("Guide inputs changed; use a new --root")
        for name, expected in saved["sha256"].items():
            if d.digest(folder/name) != expected:
                raise ValueError("Guide cache checksum mismatch: " + name)
        with np.load(folder/"guides.npz", allow_pickle=False) as f:
            guides = {i:f[str(i)] for i in range(len(cases))}
        for i,g in guides.items():
            if g.shape != (7,*inputs[i].shape[-2:]) or not np.isfinite(g).all():
                raise ValueError("Invalid cached guide")
        print("Reusing verified guides:", folder, flush=True)
        return guides, folder
    temp = folder.with_name(folder.name + ".building")
    temp.mkdir(parents=True, exist_ok=False)
    guides, rows, selected = {}, [], []
    for i,(row,img,kidney,_,crop) in enumerate(cases):
        fold = int(row["held_out_fold"]) if row["split"]=="train" else None
        start = time.perf_counter()
        mask = kidney[crop]
        g, donors = ma.project(img[crop], mask, library, k=k,
                               exclude_fold=fold, exclude_exam=row["exam_id"],
                               deformable=deformable)
        guides[i] = np.concatenate((g,geometry(mask)), axis=0)
        if guides[i].shape != (7,*inputs[i].shape[-2:]) or not np.isfinite(guides[i]).all():
            raise ValueError("Invalid guide for " + row["filename"])
        for donor in donors:
            if donor["donor_exam"] == row["exam_id"] or (fold is not None and donor["donor_fold"]==fold):
                raise ValueError("Self/fold donor leakage")
            if donor["donor_exam"] not in train_exams:
                raise ValueError("Non-training donor")
            selected.append(dict(filename=row["filename"],exam=row["exam_id"],split=row["split"],**donor))
        if len({p["donor_exam"] for p in donors}) != len(donors):
            raise ValueError("Repeated donor exam")
        support = g[4][mask]
        rows.append(dict(filename=row["filename"],exam=row["exam_id"],split=row["split"],
                         excluded_fold=fold,n_donors=len(donors),
                         mean_support=float(support.mean()) if support.size else 0.,
                         supported_fraction=float((support>1e-6).mean()) if support.size else 0.,
                         preparation_ms=1000*(time.perf_counter()-start)))
        if (i+1)%25==0:
            print("Multi-Atlas guides",i+1,"/",len(cases),flush=True)
    o.write_csv(temp/"library.csv",manifest)
    if not selected:
        raise ValueError("No atlas donors selected")
    o.write_csv(temp/"donors.csv",selected)
    o.write_csv(temp/"registration.csv",rows)
    np.savez_compressed(temp/"guides.npz",**{str(i):g for i,g in guides.items()})
    files = ("library.csv","donors.csv","registration.csv","guides.npz")
    (temp/"protocol.json").write_text(json.dumps(dict(protocol=protocol,
         sha256={name:d.digest(temp/name) for name in files}),indent=2),encoding="utf-8")
    temp.rename(folder)
    return guides, folder


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results/family_g_17/atlas_a3"))
    args=p.parse_args()
    cv2.setNumThreads(1)
    cases,inputs,_=d.read_native(SOURCE,check_student=False)
    _,folder=prepare_guides(args.root,cases,inputs)
    print("A3 atlas:",folder,flush=True)

if __name__=="__main__":
    main()
