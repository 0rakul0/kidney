"""Matched audit on the original low-Dice training cohort."""
import json
from pathlib import Path
import numpy as np
import cv2
import torch
from . import distill_native_inner as d
from . import train_oof_resolutions as o
from .native_capsule_fallback import OUT
from .export_native_teachers import export

PARENTS=Path('results/native_parents_01')
OLD=Path('results/distill_native_02/pseudomasks')
NEW=OUT/'pseudomasks'

def generate(OUT=OUT):
    _,_,geom=d.read_native(OUT)
    o.write_csv(OUT/'geometry.csv',geom)
    protocol=json.loads((OUT/'protocol.json').read_text())
    protocol['parents']=str(PARENTS.resolve())
    for p in (*d.teacher_paths(PARENTS),OUT/'geometry.csv'):
        protocol['sha256'][p.name]=d.digest(p)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    export(OUT,OUT)

def review(OUT=OUT, OLD=OLD, count=48):
    NEW=OUT/"pseudomasks"
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    curr={r['filename']:r for r in o.read_csv(NEW/'review.csv')}
    cap={r['filename']:r for r in o.read_csv(OUT/'capsule.csv')}
    audit=[]
    tiles=[]
    body=['<!doctype html><meta charset="utf-8"><title>Revisão dos 48 casos</title><style>body{font:18px system-ui;max-width:1050px;margin:auto}img{width:49%}section{border-top:1px solid #ccc;padding:16px}</style><h1>48 casos de treino com Dice cortical inicial abaixo de 0,50</h1><p>Esquerda — antes. Direita — depois. Amarelo indica a referência e azul a pseudomáscara. As imagens usam o mesmo enquadramento. Revisão técnica sem alteração dos rótulos manuais.</p>']
    (NEW/'matched').mkdir(exist_ok=True)
    body[0]=body[0].replace('48 casos',f'{count} casos')
    for r in o.read_csv(OLD/'review.csv'):
        name=r['filename']
        new=curr[name]
        c=cap[name]
        assert c['split']=='train'
        y=o.labels(name)[0]==1
        y2=o.labels(name,2)[0]==1
        m=o.pipe.read_gray(NEW/'cortex'/name)>0
        k=o.pipe.read_gray(OUT/'train'/name)>0
        a,b=float(r['manual_cortex_dice']),float(new['manual_cortex_dice'])
        assert abs(b-o.pipe.binary_dice(m,y))<1e-6 and not (m&~k).any()
        dist=torch.from_numpy(np.load(NEW/'probabilities'/Path(name).with_suffix('.npy')))
        conf=d.confidence(dist[None])[0].numpy()
        h,w=conf.shape
        i,j=int(new['top'] or 0),int(new['left'] or 0)
        inside=k[i:i+h,j:j+w]
        pred=m[i:i+h,j:j+w]
        cause=('sem_cortex' if not m.any() else 'exclusao_capsula' if float(c['missed_cortex'])>.25
               else 'discordancia_anotadores' if o.pipe.binary_dice(y,y2)<.5 else
               'discordancia_professores' if float(new['teachers_cortex_dice'])<.5 else 'rever_contorno')
        flag=cause if b<.5 else 'atingiu_0.50'
        audit.append(dict(filename=name,original_rank=r['rank'],rank=new['rank'],dice_before=a,dice_after=b,
            change=b-a,missed_before=c.get('old_missed_cortex',c.get('previous_missed')),missed_after=c['missed_cortex'],
            agreement_manual=o.pipe.binary_dice(y,y2),dice_second=o.pipe.binary_dice(m,y2),
            teachers_before=r['teachers_cortex_dice'],teachers_after=new['teachers_cortex_dice'],
            confidence=float(conf[inside].mean()) if inside.any() else None,
            confidence_cortex=float(conf[pred].mean()) if pred.any() else None,flag=flag))
        if a>=.5:
            continue
        rank=int(r['rank'])
        img=o.pipe.read_gray(o.FULL/'images'/name)
        old=o.pipe.read_gray(OLD/'cortex'/name)>0
        yy,xx=np.where(y|old|m)
        box=np.s_[max(0,yy.min()-18):yy.max()+19,max(0,xx.min()-18):xx.max()+19]
        body.append(f'<section><b>{rank:02} · {a:.3f} → {b:.3f} · {flag}</b><br>')
        pair=[]
        for idx,mask in enumerate([old,m]):
            view=cv2.cvtColor(img[box],cv2.COLOR_GRAY2BGR)
            for v,color in [(y,(0,220,255)),(mask,(255,210,0))]:
                cv2.drawContours(view,cv2.findContours(v[box].astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,color,2)
            path=f'matched/{rank:02}_{idx}.png'
            assert cv2.imwrite(str(NEW/path),view)
            body.append(f'<a href="{path}"><img src="{path}" loading="lazy"></a>')
            tile=np.zeros((150,200,3),np.uint8)
            scale=min(200/view.shape[1],150/view.shape[0])
            thumb=cv2.resize(view,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            tile[:thumb.shape[0],:thumb.shape[1]]=thumb
            pair.append(tile)
        tile=np.hstack(pair)
        cv2.putText(tile,f'{rank}  {a:.2f} -> {b:.2f}',(5,145),0,.48,(255,255,255),1,cv2.LINE_AA)
        tiles.append(tile)
        body.append('</section>')
    assert len(tiles)==count and len(audit)==234
    for i in range((count+11)//12):
        assert cv2.imwrite(str(NEW/f'panel_{i}.png'),np.vstack([np.hstack(tiles[j:j+3]) for j in range(12*i,min(count,12*i+12),3)]))
    o.write_csv(NEW/'audit.csv',audit)
    o.write_csv(NEW/f'audit{count}.csv',[r for r in audit if r['dice_before']<.5])
    (NEW/f'{count}.html').write_text(''.join(body),encoding='utf8')
    print('Recovered',sum(r['dice_after']>=.5 for r in audit[:count]),flush=True)

if __name__=='__main__':
    if not (NEW/'review.csv').exists():
        generate()
    review()

