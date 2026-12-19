from pathlib import Path
import csv,hashlib,zipfile
d=Path('docs/experimentos/cortex_nativo')
assert len(list(csv.DictReader(open(d/'imagens.csv',encoding='utf-8-sig'))))==600
assert len(list(csv.DictReader(open(d/'pendentes.csv',encoding='utf-8-sig'))))==30
sources=list(d.glob('*'))+list(Path('src/segmentation/experiments').glob('*.py'))+[Path('output/revisao33.py'),Path('output/tests_recovery.log'),Path('tests/test_native_cortex_recovery.py')]
models=[]
for i in [2,3,4,5]:
 p=Path(f'results/native_capsule_0{i}')
 for f in (p,p/'pseudomasks'):
  sources.extend(t for t in f.glob('*') if t.suffix in {'.json','.csv'})
 if i==4:
  models.extend([*p.glob('fold_?.pth'),p/'protocol.json',p/'folds.csv'])
 if i==5:
  assert len(list((p/'pseudomasks/cortex').glob('*.png')))==234
  for mask in (p/'val').glob('*.png'):
   assert mask.read_bytes()==(p.with_name('native_capsule_04')/'val'/mask.name).read_bytes()
for i in [2,5,6]:
 p=Path(f'results/distill_native_0{i}')
 models.extend([p/'best.pth',p/'best.meta.json',p/'protocol.json'])
 sources.extend(t for t in p.glob('*') if t.suffix in {'.json','.csv'})
for label,files in [('metricas',sources),('pesos',models)]:
 out=Path('output')/(label+'_cortex_nativo.zip')
 with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED if label=='metricas' else zipfile.ZIP_STORED) as z:
  for f in files:z.write(f)
  z.writestr('SHA256SUMS.txt',''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.as_posix()+'\n' for f in files))
 with zipfile.ZipFile(out) as z:
  assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
  print(out,len(z.namelist()),out.stat().st_size)
