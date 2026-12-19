"""Bundle the local experimental outputs without the original patient images."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import hashlib,csv

d=Path('docs/experimentos/confianca_nativa')
r=Path('results')
cap=r/'native_capsule_02'
src=Path('src/segmentation/experiments')
runs=[r/f'distill_native_0{i}' for i in range(2,5)]
assert len(list(csv.DictReader(open(d/'imagens.csv',encoding='utf-8-sig'))))==900
assert len(list(csv.DictReader(open(d/'epocas.csv',encoding='utf-8-sig'))))==18
assert len(list(csv.DictReader(open(d/'revisao_visual_48.csv',encoding='utf-8-sig'))))==48
files=list(d.glob('*'))+list(src.glob('*.py'))+[Path('tests/test_native_confidence.py'),Path(__file__).relative_to(Path.cwd()),Path('output/notas_revisao48.py'),Path('output/tests_confidence.log')]
for root in [r/'native_capsule_01',cap,*runs]:
    for p in [root,root/'pseudomasks']:
        files.extend(f for f in p.glob('*') if f.suffix in {'.csv','.json'})
weights=list(cap.glob('fold_?.pth'))+[cap/'protocol.json',cap/'folds.csv']
for root in runs:
    weights.extend([root/f for f in ('best.pth','best.meta.json','protocol.json')])
bundle=Path('output')
for group,items,comp in [('metricas_confianca_nativa',files,ZIP_DEFLATED),('pesos_confianca_nativa',weights,ZIP_STORED)]:
    out=bundle/(group+'.zip')
    with ZipFile(out,'w',compression=comp) as z:
        for p in items:
            z.write(p)
        z.writestr('SHA256SUMS.txt',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n' for p in items))
    with ZipFile(out) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))
        print(out,len(z.namelist()),out.stat().st_size)

