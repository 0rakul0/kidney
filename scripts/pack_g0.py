"""Local validation archive. Contains exam identifiers and model outputs."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
import json
import numpy as np

doc=Path("docs/experimentos/g0_manual")
out=Path("results/g0_manual_01")
src=Path("src/segmentation/experiments")
data=[doc/"README.md",doc/"atlas.html",src/"g0_atlas.html",*doc.glob("*.csv"),*out.glob("*.log"),*out.glob("F*/checkpoint.json"),
      *src.glob("g0_*.py"),Path("scripts/pack_g0.py"),Path("tests/test_g0_manual.py")]
png=list(out.glob("F*/*/*.png"))
prob=list(out.glob("F*/*/*.npy"))
assert len(png)==1500 and len(prob)==1200
for path in prob:
    arr=np.load(path)
    assert arr.ndim==2 and np.isfinite(arr).all() and 0<=arr.min()<=arr.max()<=1
for path in out.glob("F*/checkpoint.json"):
    meta=json.loads(path.read_text())
    folder="f11_f14_01" if meta["model"]=="F5" else "f7_f10_01"
    assert hashlib.sha256((out.parent/folder/path.parent.name/"best.pth").read_bytes()).hexdigest()==meta["sha256"]
with Path("output/g0_sha256.txt").open("w") as manifest:
    for tag,files in (("metricas",data),("mascaras",png+[doc/"geometria.csv"]),
                      ("probabilidades",prob+[doc/"geometria.csv"])):
        target=Path(f"output/g0_{tag}.zip")
        with ZipFile(target,"w",compression=ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(files):
                z.write(p)
        with ZipFile(target) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(files))==len(files)
        with target.open("rb") as f:
            print(hashlib.file_digest(f,"sha256").hexdigest(),target.name,file=manifest)
        print(tag,len(files),target.stat().st_size,flush=True)
