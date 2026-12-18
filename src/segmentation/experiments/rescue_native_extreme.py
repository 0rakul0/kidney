"""Separate exploratory rescue for extreme uncertainty, never modify the training arms."""
import csv,shutil,hashlib
from pathlib import Path

root=Path('results')
a=root/'native_capsule_02'
b=root/'native_capsule_03'
c=root/'native_capsule_04'
out=root/'native_capsule_05'
doc=Path('docs/experimentos/cortex_nativo')

def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def rescue(r):
    return int(r['guard']) and float(r['confidence'])<.4 and float(r['alternative'])>=.8

def run():
    rows=read(c/'capsule.csv')
    candidates={r['filename']:r for r in read(b/'capsule.csv')}
    ref={r['filename']:r for r in read(a/'pseudomasks/review.csv')}
    reviews=read(c/'pseudomasks/review.csv')
    out.mkdir(exist_ok=False)
    (out/'pseudomasks').mkdir()
    actions={}
    for r in rows:
        name=r['filename']
        relative=Path(r['split'])/name
        r['rescue']=int(rescue(r))
        r['source']='native_capsule_04'
        if r['rescue']:
            assert r['split']=='train' and (b/relative).read_bytes()==(a/relative).read_bytes()
            r.update(candidates[name])
            r['source']='native_capsule_02'
            actions[name]=ref[name]
        source=root/r['source']/relative
        r['sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        (out/r['split']).mkdir(exist_ok=True)
        shutil.copyfile(source,out/relative)
    for r in reviews:
        name=r['filename']
        src=a if name in actions else c
        if name in actions:
            r.update(actions[name])
        r['source']=src.name
        r['status']='pending_expert_review'
        for folder in ['labels','cortex','probabilities']:
            rel=Path('pseudomasks')/folder/(name if folder!='probabilities' else Path(name).with_suffix('.npy'))
            (out/rel.parent).mkdir(exist_ok=True)
            if folder!='probabilities':
                shutil.copyfile(src/rel,out/rel)
            else:
                r['probability_file']=(src/rel).as_posix()
    reviews.sort(key=lambda r:float(r['manual_cortex_dice']))
    for i,r in enumerate(reviews,1):
        r['rank']=i
    write(out/'capsule.csv',rows)
    write(out/'pseudomasks/review.csv',reviews)
    write(doc/'pendentes.csv',[r for r in reviews if float(r['manual_cortex_dice'])<.5])
    print(len(actions),sum(float(r['manual_cortex_dice'])<.5 for r in reviews),sum(int(r['cortex_pixels'])==0 for r in reviews))

if __name__=='__main__':
    run()
