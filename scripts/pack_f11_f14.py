"""Local-only archives with pseudonymous exam IDs. Includes archived F8 reference."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

root=Path("results/f11_f14_01")
dest=Path("docs/experimentos/f11_f14")
out=Path("output")
src=Path("src/segmentation/experiments")
metrics=[*dest.glob("*.csv"),dest/"README.md",*root.glob("*.log"),*src.glob("*.py"),
         Path("scripts/pack_f11_f14.py"),Path("tests/test_f11_f14.py")]
weights=[]
masks=list((root/"mascaras").glob("F*/*.png"))
assert len(masks)==900
legacy={}
with ZipFile(out/"f7_f10_metricas.zip") as previous:
    for arm in (5,8,11,12,13,14):
        for seed in (42,123,2026):
            folder=(Path("results/f7_f10_01") if arm==8 else root)/f"F{arm}_s{seed}"
            meta=json.loads((folder/"best.meta.json").read_text())
            assert meta["architecture"]==f"F{arm}" and meta["protocol"]["seed"]==seed
            for prefix in ("val","soft","reader2"):
                assert len(list(folder.glob(f"{prefix}_*.csv")))==meta["validation"]["epochs_run"]+1
            for script,sha in meta["protocol"]["sha256"].items():
                if not script.endswith(".py"):
                    continue
                path=src/script
                body=path.read_bytes()
                if arm==8 and hashlib.sha256(body).hexdigest()!=sha:
                    body=previous.read(path.as_posix())
                    legacy["archived_F8/"+path.as_posix()]=body
                assert hashlib.sha256(body).hexdigest()==sha,script
            assert hashlib.sha256((folder/"best.pth").read_bytes()).hexdigest()==meta["validation"]["sha256"]
            metrics.extend([*folder.glob("*.csv"),*folder.glob("*.json")])
            weights.extend([folder/"best.pth",folder/"best.meta.json",folder/"protocol.json"])
with (out/"f11_f14_sha256.txt").open("w") as manifest:
    for group,files in (("metricas",metrics),("mascaras",masks),("pesos",weights)):
        target=out/f"f11_f14_{group}.zip"
        with ZipFile(target,"w",compression=ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(files):
                z.write(p)
            if group=="metricas":
                for name,body in legacy.items():
                    z.writestr(name,body)
        with ZipFile(target) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        with target.open("rb") as f:
            print(hashlib.file_digest(f,"sha256").hexdigest(),target.name,file=manifest)
        print(target,target.stat().st_size,flush=True)
