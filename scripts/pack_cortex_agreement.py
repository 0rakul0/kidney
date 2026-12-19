"""Validate and archive reader comparison outputs locally."""
from pathlib import Path
import hashlib
import csv
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

doc=Path("docs/experimentos/concordancia_f5_f8")
root=Path("results/cortex_agreement_01")
out=Path("output")
src=Path("src/segmentation/experiments")
code=[src/name for name in ("export_cortex_probabilities.py","cortex_agreement.py","cortex_sensitivity.py",
      "summarize_cortex_agreement.py","cortex_review.py","cortex_review.html")]
with (root/"probabilidades.csv").open(encoding="utf-8-sig") as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len({(r["model"],r["filename"]) for r in rows})==300
probs=[]
for r in rows:
    p=root/r["model"]/(r["filename"]+".npy")
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r["prob_sha256"]
    probs.append(p)
maps=list((root/"maps").glob("V*.npz"))
assert len(maps)==50
for p in maps:
    with np.load(p) as z:
        for model in ("F5","F8"):
            ent=z[model+"_entropy"]
            js=z[model+"_js"]
            assert (ent>=0).all() and (ent<=1).all() and (js>=0).all() and (js<=ent+1e-6).all()
            assert z[model+"_error"].max()<=3
metrics=[*doc.glob("*.csv"),doc/"README.md",doc/"atlas.html",root/"probabilidades.csv",*code,Path("scripts/pack_cortex_agreement.py")]
with (out/"concordancia_sha256.txt").open("w") as f:
    for tag,paths in (("metricas",metrics),("mapas",maps),("probabilidades",probs+[root/"probabilidades.csv"])):
        dest=out/f"concordancia_{tag}.zip"
        with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(paths):
                z.write(p)
        with ZipFile(dest) as z:
            assert z.testzip() is None and len(z.namelist())==len(paths)
        with dest.open("rb") as stream:
            print(hashlib.file_digest(stream,"sha256").hexdigest(),dest.name,file=f)
        print(tag,len(paths),dest.stat().st_size,flush=True)
