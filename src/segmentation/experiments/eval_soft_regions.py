"""Measure pixel counts on full native validation frames with two complete references."""
import json,hashlib
import torch
import cv2
import numpy as np
from . import train_oof_resolutions as o
from . import distill_native_inner as d
from .report_soft_tversky import DEST, RUNS, METHODS, BETA, read, save

@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    root=RUNS[7]
    source=RUNS[7].with_name('native_capsule_04')
    assert d.digest(root/'geometry.csv')==d.digest(source/'geometry.csv')
    hashes={r['filename']:r['input_hash'] for r in read(root/'geometry.csv')}
    samples=[]
    for r in read(root/'annotations.csv'):
        if r['split']!='val' or r['paired']!='1':
            continue
        name=r['filename']
        img=o.pipe.read_gray(o.FULL/'images'/name)
        k=o.pipe.read_gray(source/'val'/name)>0
        crop=o.dimensions(k)[0]
        a,b=o.labels(name)[0],o.labels(name,2)[0]
        case=(r,img,k,a,crop)
        item=o.preprocess(case,0)
        assert hashlib.sha256(item.numpy().tobytes()).hexdigest()==hashes[name]
        b_roi=b[crop].copy()
        b_roi[~k[crop]]=0
        samples.append((case,item,b==1,torch.from_numpy(b_roi)[None].to(o.DEVICE)))
    assert len(samples)==49
    rows=[]
    stats=[]
    for i,path in RUNS.items():
        best=json.loads((path/'summary.json').read_text())
        net=o.student().to(memory_format=torch.channels_last).eval()
        epochs=[best['epoch']] if i==5 else range(6)
        for epoch in epochs:
            file=path/('best.pth' if epoch==best['epoch'] else f'epoch_{epoch}.pth')
            net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
            folder=path if i>=7 else path.parent/'human_consensus_controls'/path.name
            check={r['filename']:float(r['cortex_iou']) for r in read(folder/f'val_{epoch}.csv')}
            batch=[]
            for case,item,b,bc in samples:
                name=case[0]['filename']
                x,y,_=o.collate([item])
                h,w=item.shape[1:]
                z=net(x)[:,:,:h,:w]
                mask=d.full_labels(z[0].softmax(0),case)==1
                a=case[3]==1
                assert abs((mask&a).sum()/(mask|a).sum()-check[name])<1e-6
                y=y[:,:h,:w]
                valid=torch.ones_like(y,dtype=torch.bool)
                loss={f'soft_tv_{int(round(100*beta))}':d.cortical_tversky(z,y,valid,beta,bc).item() for beta in BETA.values()}
                row=dict(model=METHODS[i],epoch=epoch,selected=int(epoch==best['epoch']),filename=name,exam=case[0]['exam'],**loss)
                for label,region in [('both',a&b),('single',a^b),('neither',~(a|b))]:
                    row[label]=int(region.sum())
                    row[label+'_pred']=int((region&mask).sum())
                batch.append(row)
            rows.extend(batch)
            sums={k:sum(x[k] for x in batch) for k in ['both','single','neither','both_pred','single_pred','neither_pred']}
            stats.append(dict(model=METHODS[i],epoch=epoch,selected=int(epoch==best['epoch']),
                both_recall=sums['both_pred']/sums['both'],single_fraction=sums['single_pred']/sums['single'],
                outside_fraction=sums['neither_pred']/sum(sums[k+'_pred'] for k in ['both','single','neither']),
                **sums,**{k:np.mean([r[k] for r in batch]) for k in loss}))
        print(i,flush=True)
    save('regioes_imagens.csv',rows,DEST)
    save('regioes_epocas.csv',stats,DEST)

if __name__=='__main__':
    run()

