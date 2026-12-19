"""Matched validation report for G3b/G4 and the archived F5/F8 controls."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
from .g1_g2_atlas import SOURCE, SEEDS


REGIONS=("cortex","medulla","central_echo_complex","mean_foreground")
REFERENCES=("A1_50","A2_49","soft_49")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(folder, exams, fold_hash, annotation_hash):
    saved=json.loads((folder/"summary.json").read_text())
    protocol=json.loads((folder/"protocol.json").read_text())
    if protocol["sha256"]["folds.csv"]!=fold_hash or protocol["sha256"]["annotations.csv"]!=annotation_hash:
        raise ValueError("Different evaluation protocol: "+str(folder))
    if protocol.get("test_access",False):
        raise ValueError("Unexpected test access")
    if digest(folder/"best.pth")!=saved["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    epoch=int(saved["epoch"])
    tables=[read(folder/f"val_{epoch}.csv"),
            [r for r in read(folder/f"reader2_{epoch}.csv") if int(r["paired"])],
            read(folder/f"soft_{epoch}.csv")]
    result={}
    for ref, rows, expected in zip(REFERENCES,tables,(50,49,49)):
        if len(rows)!=expected or len({r["filename"] for r in rows})!=expected:
            raise ValueError("Unexpected validation size: "+str(folder))
        result[ref]={r["filename"]:r for r in rows}
        if not result[ref].keys() <= exams.keys():
            raise ValueError("Non-validation case")
    return result


def bootstrap(delta, exam_ids, n=10000, seed=2026):
    """Resample exams with replacement; retain all images and paired seeds."""
    ids=np.array(exam_ids)
    unique=np.unique(ids)
    sums=np.array([delta[ids==g].sum() for g in unique])
    counts=np.array([(ids==g).sum() for g in unique])
    rng=np.random.default_rng(seed)
    draw=rng.integers(0,len(unique),size=(n,len(unique)))
    means=sums[draw].sum(1)/counts[draw].sum(1)
    return np.quantile(means,[.025,.975])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results/family_g_03"))
    parser.add_argument("--arm",type=int,choices=(5,8),default=8)
    parser.add_argument("--k",type=int,default=3)
    parser.add_argument("--alpha",type=float,default=.5)
    parser.add_argument("--affine-only",action="store_true")
    args=parser.parse_args()
    from .report_f11_f14 import RUNS
    baseline=f"F{args.arm}"
    tag=f"{baseline}_k{args.k}_{'affine' if args.affine_only else 'deform'}_a{args.alpha:g}"
    available={}
    for variant in ("G3b","G4"):
        paths={s:args.root/f"{variant}_{tag}_s{s}" for s in SEEDS}
        complete={s:p for s,p in paths.items() if (p/"summary.json").exists()}
        if complete:
            available[variant]=complete
    if not available:
        raise ValueError("No completed G3b/G4 run")
    seeds=sorted(set.intersection(*(set(p) for p in available.values())))
    if not seeds:
        raise ValueError("No matched seed across completed variants")
    runs={baseline:{s:RUNS[f"{baseline}_s{s}"] for s in seeds},**available}
    exams={r["filename"]:r["exam_id"] for r in read(SOURCE/"folds.csv") if r["split"]=="val"}
    if len(exams)!=50 or len(set(exams.values()))!=40:
        raise ValueError("Unexpected validation manifest")
    annotation_hash=digest(runs[baseline][seeds[0]]/"annotations.csv")
    folds=digest(SOURCE/"folds.csv")
    tables={m:{s:load_run(paths[s],exams,folds,annotation_hash) for s in seeds}
            for m,paths in runs.items()}
    summary,contrast=[],[]
    for ref in REFERENCES:
        names=sorted(tables[baseline][seeds[0]][ref])
        if any(set(tables[m][s][ref])!=set(names) for m in tables for s in seeds):
            raise ValueError("Unmatched validation images")
        groups=[exams[f] for f in names]
        for region in REGIONS:
            for metric in ("dice","iou"):
                key=f"{region}_{metric}"
                values={m:np.array([[float(tables[m][s][ref][f][key]) for f in names] for s in seeds])
                        for m in tables}
                for m,v in values.items():
                    summary.append(dict(model=m,reference=ref,region=region,metric=metric,
                                        n_images=len(names),n_exams=len(set(groups)),
                                        seeds=";".join(map(str,seeds)),mean=float(v.mean()),
                                        seed_sd=float(v.mean(1).std(ddof=1)) if len(seeds)>1 else ""))
                pairs=[(m,baseline) for m in values if m!=baseline]
                if "G3b" in values and "G4" in values:
                    pairs.append(("G4","G3b"))
                for a,b in pairs:
                    delta=(values[a]-values[b]).mean(0)
                    lo,hi=bootstrap(delta,groups)
                    contrast.append(dict(model=a,control=b,reference=ref,region=region,metric=metric,
                                         n_images=len(names),n_exams=len(set(groups)),
                                         seeds=";".join(map(str,seeds)),delta=float(delta.mean()),
                                         p025=float(lo),p975=float(hi)))
    out=args.root/f"report_{tag}"
    out.mkdir(parents=True,exist_ok=True)
    write(out/"summary.csv",summary)
    write(out/"contrasts.csv",contrast)
    (out/"protocol.json").write_text(json.dumps(dict(seeds=seeds,models=list(tables),
        bootstrap=10000,unit="exam",test_access=False,source_sha256=folds,
        exploratory=True,conditional_on_selected_validation_weights=True),indent=2))
    for r in summary:
        if r["reference"]=="soft_49" and r["metric"]=="iou":
            print(r["model"],r["region"],round(100*r["mean"],3))
    print("Report:",out,flush=True)


if __name__=="__main__":
    main()
