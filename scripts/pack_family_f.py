"""Local-only archive including exam identifiers. Run from project root."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
import json

root=Path("results/family_f_01")
dest=Path("docs/experimentos/familia_f")
out=Path("output")
out.mkdir(exist_ok=True)
src=Path("src/segmentation/experiments")
code=[*src.glob("*.py"),*Path("scripts").glob("*family_f.*"),Path("tests/test_family_f.py"),
      *root.glob("original/*.py")]
metrics=[*dest.glob("*.csv"),*dest.glob("*.md"),*root.glob("*.log"),*code]
weights=[]
masks=list((root/"mascaras").glob("F*/*.png"))
assert len(masks)==400
for tag in [f"F{i}" for i in range(7)]+["F2b"]:
    folder=root/tag
    assert len(list(folder.glob("val_*.csv")))==6
    assert len(list(folder.glob("epoch_*.pth")))==6
    meta=json.loads((folder/"best.meta.json").read_text())
    assert meta["architecture"]==tag
    for script,sha in meta["protocol"]["sha256"].items():
        if script.endswith(".py"):
            assert any(p.name==script and hashlib.sha256(p.read_bytes()).hexdigest()==sha for p in code),script
    assert hashlib.sha256((folder/"best.pth").read_bytes()).hexdigest()==meta["validation"]["sha256"]
    metrics.extend([*folder.glob("*.csv"),*folder.glob("*.json")])
    weights.extend([folder/"best.pth",folder/"best.meta.json",folder/"protocol.json"])
with (out/"familia_f_sha256.txt").open("w") as manifest:
    for group,files in (("metricas",metrics),("mascaras",masks),("pesos",weights)):
        target=out/f"familia_f_{group}.zip"
        with ZipFile(target,"w",compression=ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(files):
                z.write(p)
        with ZipFile(target) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(files))==len(files)
        with target.open("rb") as f:
            print(hashlib.file_digest(f,"sha256").hexdigest(),target.name,file=manifest)
        print(target,target.stat().st_size,flush=True)
