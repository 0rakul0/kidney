from pathlib import Path
import csv,hashlib,zipfile,json
d=Path('docs/experimentos/consenso_humano')
r=Path('results')
s=Path('src/segmentation/experiments')
base=r/'human_consensus_controls'
models=[]
files=list(d.glob('*'))+list(s.glob('*.py'))+[Path('output/tests_human.log'),Path('tests/test_human_consensus.py'),Path('output/pack_human_consensus.py')]
files.extend(f for f in base.rglob('*') if f.suffix in ('.json','.csv'))
for i in [2,5,6,7,8]:
    root=r/f'distill_native_0{i}'
    if i>=7:
        assert (root/'annotations.csv').read_bytes()==(base/'annotations.csv').read_bytes()
        assert len(list(root.glob('epoch_*.pth')))==6
        assert len(list(csv.DictReader(open(root/'history.csv'))))==6
        models.extend(root/f for f in ['best.pth','best.meta.json','protocol.json','summary.json'])
    files.extend(f for f in root.iterdir() if f.suffix in ['.csv','.json'])
files.extend(r/'native_capsule_04'/f for f in ['protocol.json','folds.csv','sizes.csv','capsule.csv'])
for filename,n in [('comparacao.csv',25),('epocas.csv',75),('imagens.csv',3705),('diferencas.csv',462)]:
    assert len(list(csv.DictReader(open(d/filename,encoding='utf-8-sig'))))==n,filename
for label,items in [('metricas',files),('pesos',models)]:
    out=Path('output')/(label+'_consenso_humano.zip')
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED if label=='metricas' else zipfile.ZIP_STORED) as z:
        for p in items:z.write(p)
        z.writestr('SHA256SUMS.txt',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n' for p in items))
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
        print(out,len(items),out.stat().st_size)
