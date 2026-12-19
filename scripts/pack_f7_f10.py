"""Local comparison archive. Includes exam IDs. Do not publish the raw CSV files."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile,ZIP_DEFLATED

root=Path("results/f7_f10_01")
dest=Path("docs/experimentos/f7_f10")
out=Path("output")
out.mkdir(exist_ok=True)
src=Path("src/segmentation/experiments")
code=[*src.glob("*.py"),Path("scripts/pack_f7_f10.py"),Path("tests/test_f7_f10.py")]
metrics=[*dest.glob("*.csv"),dest/"README.md",*root.glob("*.log"),*code]
weights=[]
masks=list((root/"mascaras").glob("F*/*.png"))
assert len(masks)==600
for arm in range(7,11):
    for seed in (42,123,2026):
        folder=root/f"F{arm}_s{seed}"
        meta=json.loads((folder/"best.meta.json").read_text())
        assert meta["architecture"]==f"F{arm}" and meta["protocol"]["seed"]==seed
        for prefix in ("val","soft","reader2"):
            assert len(list(folder.glob(f"{prefix}_*.csv")))==meta["validation"]["epochs_run"]+1
        for script,sha in meta["protocol"]["sha256"].items():
            if script.endswith(".py"):
                assert hashlib.sha256((src/script).read_bytes()).hexdigest()==sha,script
        assert hashlib.sha256((folder/"best.pth").read_bytes()).hexdigest()==meta["validation"]["sha256"]
        metrics.extend([*folder.glob("*.csv"),*folder.glob("*.json")])
        weights.extend([folder/"best.pth",folder/"best.meta.json",folder/"protocol.json"])
with (out/"f7_f10_sha256.txt").open("w") as manifest:
    for group,files in (("metricas",metrics),("mascaras",masks),("pesos",weights)):
        target=out/f"f7_f10_{group}.zip"
        with ZipFile(target,"w",compression=ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(files):
                z.write(p)
        with ZipFile(target) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(files))==len(files)
        with target.open("rb") as f:
            print(hashlib.file_digest(f,"sha256").hexdigest(),target.name,file=manifest)
        print(target,target.stat().st_size,flush=True)
