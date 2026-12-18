"""Package the completed native experiments locally, preserving the historical run."""
from pathlib import Path
import hashlib
import json
import zipfile

out=Path('output')
root=Path('results/native_experts_01')
docs=Path('docs/experimentos/especialistas_nativos')
runs=[Path('results/distill_native_07')]+[root/f'E{i}' for i in range(1,6)]
metrics=[*docs.glob('*.csv'),docs/'README.md',*root.glob('E*.log'),root/'E1_trainer.py',
         *Path('src/segmentation/experiments').glob('*.py'),out/'run_native_experts.ps1',
         out/'tests_native_experts.log',Path('tests/test_native_experts.py'),Path(__file__).resolve().relative_to(Path.cwd())]
weights=[]
masks=list((root/'mascaras').glob('*/*.png'))
assert len(masks)==300
for p in runs:
    assert len(list(p.glob('val_*.csv')))==6
    meta=json.loads((p/'summary.json').read_text())
    assert hashlib.sha256((p/'best.pth').read_bytes()).hexdigest()==meta['sha256']
    metrics.extend([*p.glob('*.csv'),*p.glob('*.json')])
    weights.extend([p/'best.pth',p/'best.meta.json',p/'protocol.json'])

with (out/'especialistas_sha256.txt').open('w') as hashes:
    for category,paths in [('metricas',metrics),('pesos',weights),('mascaras',masks)]:
        target=out/f'{category}_especialistas_nativos.zip'
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for path in sorted(paths):
                z.write(path)
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
            assert len(z.namelist())==len(set(paths))==len(paths)
        with target.open('rb') as f:
            print(hashlib.file_digest(f,'sha256').hexdigest(),target.name,file=hashes)
        print(target,target.stat().st_size)
