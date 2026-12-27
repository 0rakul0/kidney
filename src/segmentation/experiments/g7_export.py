"""Export completed G7 runs as compact, shareable archives inside results."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path("results/family_g_16")
ARMS=("control","G7a","G7b","G7c","G7e","G7f","G7g","G7h","G8a","G8b","G8c1","G8c2","G8c3","G8c4","G8d","G8e0","G8e1","G8e2","G8e3")
SEEDS=(42,123,2026)

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def export_results(root,arm,seeds=SEEDS):
    root=Path(root)
    seeds=tuple(sorted(seeds))
    if arm not in ARMS or not seeds or len(set(seeds))!=len(seeds) or any(s not in SEEDS for s in seeds):
        raise ValueError("Invalid arm or seeds")
    files=[]
    for seed in seeds:
        run=root/f"{arm}_s{seed}"
        protocol=json.loads((run/"protocol.json").read_text())
        summary=json.loads((run/"summary.json").read_text())
        if protocol["arm"]!=arm or protocol["seed"]!=seed:
            raise ValueError("Run identity mismatch: "+str(run))
        if protocol["epochs"]!=summary["epochs_run"] or not 0<=summary["epoch"]<=summary["epochs_run"]:
            raise ValueError("Run not complete: "+str(run))
        if digest(run/"best_adapter.pth")!=summary["sha256"]:
            raise ValueError("Adapter checksum mismatch: "+str(run))
        names=["protocol.json","summary.json","history.csv","annotations.csv"]
        if protocol.get("a3_version"):
            names.append("a3_audit.csv")
        if protocol.get("atlas_reference")=="A3_strict_agreement_paired_only":
            names.extend("atlas_"+n for n in ("library.csv","donors.csv","registration.csv","protocol.json"))
        names.extend(f"val_{i}.csv" for i in range(summary["epochs_run"]+1))
        for name in names:
            p=run/name
            if not p.is_file():
                raise FileNotFoundError(p)
            files.append((p,f"{run.name}/{name}"))
    dest=root/"exports"
    dest.mkdir(parents=True,exist_ok=True)
    tag="G7_control" if arm=="control" else arm
    suffix="" if seeds==SEEDS else "_"+"_".join(f"s{s}" for s in seeds)
    target=dest/f"{tag}{suffix}_resultados.zip"
    with NamedTemporaryFile(dir=dest,suffix=".tmp",delete=False) as f:
        temp=Path(f.name)
    try:
        with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
            for path,name in files:
                z.write(path,name)
        with ZipFile(temp) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP integrity check failed")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    print("Results archive:",target,flush=True)
    return target

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=ARMS,default="control")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--seed",type=int,choices=SEEDS,help="Export one seed instead of all three")
    a=p.parse_args()
    export_results(a.root,a.arm,SEEDS if a.seed is None else (a.seed,))

if __name__=="__main__":
    main()
