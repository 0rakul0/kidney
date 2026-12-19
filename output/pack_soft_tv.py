from pathlib import Path
import json,hashlib,zipfile,csv
d=Path('docs/experimentos/tversky_consenso')
r=Path('results')
s=Path('src/segmentation/experiments')
files=list(d.glob('*'))+list(s.glob('*.py'))+[Path('output/tests_soft_tv.log'),Path('tests/test_soft_tversky.py'),Path('output/pack_soft_tv.py')]
weights=[]
for i in (5,7,9,10,11):
    root=r/f'distill_native_{i:02}'
    files.extend(p for p in root.iterdir() if p.suffix in ('.csv','.json'))
    if i>=7:
        weights.extend(root/name for name in ['best.pth','best.meta.json','summary.json','protocol.json'])
        assert len(list(root.glob('epoch_*.pth')))==6
    else:
        files.extend((r/'human_consensus_controls'/root.name).glob('*.csv'))
for name,n in [('modelos',5),('treino',30),('imagens',6175),('epocas',125),('comparacao',25),('diferencas',660),('regioes_epocas',25),('regioes_imagens',1225)]:
    assert len(list(csv.DictReader(open(d/(name+'.csv'),encoding='utf-8-sig'))))==n,name
for label,items in [('metricas',files),('pesos',weights)]:
    out=Path('output')/(label+'_tversky_consenso.zip')
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED if label=='metricas' else zipfile.ZIP_STORED) as z:
        for p in items:z.write(p)
        z.writestr('SHA256SUMS.txt',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n' for p in items))
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
        print(out,len(items),out.stat().st_size)
