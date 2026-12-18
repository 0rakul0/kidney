"""Reload each checkpoint and audit full-size validation masks, contours and attention."""
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from . import distill_native_inner as d
from .native_architectures import build
from .report_native_experts import ROOT,DEST,RUNS,read,save
from .report_human_consensus import data,digest

o=d.oof
CLASSES=('cortex','medulla','cec')
SCALES=('w256','w384','w512','w_native')
Y,X=np.ogrid[-2:3,-2:3]
DISK=(X**2+Y**2<=4).astype('uint8')


def contour(mask):
    m=mask.astype('uint8')
    return m-cv2.erode(m,np.ones((3,3),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)


def boundary_f1(a,b):
    p,q=contour(a),contour(b)
    if not p.any() or not q.any():
        return float(not p.any() and not q.any())
    precision=(p & cv2.dilate(q,DISK)).sum()/p.sum()
    recall=(q & cv2.dilate(p,DISK)).sum()/q.sum()
    return 2*precision*recall/max(1e-12,precision+recall)


def means(rows,group,columns):
    for key in sorted({(r['model'],r[group]) for r in rows}):
        model,value=key
        subset=[r for r in rows if (r['model'],r[group])==key]
        yield dict(model=model,n=len(subset),**{group:value},
                   **{c:np.mean([r[c] for r in subset]) for c in columns})


def load(arm,path):
    net=build(arm,o.student().cpu())
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(d.DEVICE,memory_format=torch.channels_last).eval()


@torch.inference_mode()
def evaluate():
    o.set_seed(42)
    cases,inputs,geometry=d.read_native(Path('results/native_capsule_04'))
    val=[i for g in o.group_cases(cases,'val') for i in g]
    assert len(val)==50
    DEST.mkdir(parents=True,exist_ok=True)
    o.write_csv(ROOT/'geometry_reload.csv',geometry)
    assert digest(ROOT/'geometry_reload.csv')==digest(RUNS[0]/'geometry.csv')
    paired={r['filename'] for r in read(RUNS[0]/'annotations.csv') if int(r['paired'])}
    borders,weights,timing=[],[],[]
    for arm,folder in enumerate(RUNS):
        if not (folder/'summary.json').exists():
            continue
        meta=json.loads((folder/'summary.json').read_text())
        assert digest(folder/'best.pth')==meta['sha256']
        scores=data(folder,'val',meta['epoch'])
        tag=f'E{arm}'
        output=ROOT/'mascaras'/tag
        output.mkdir(parents=True,exist_ok=True)
        net=load(arm,folder/'best.pth')
        timing.append(dict(model=tag,**o.benchmark(net,[[i] for i in val],inputs)))
        net.inspect_scales=True
        for i in val:
            row,_,kidney,a,crop=cases[i]
            name=row['filename']
            x,_,_=o.collate([inputs[i]])
            h,w=inputs[i].shape[1:]
            z=net(x,[(h,w)]) if arm>=2 else net(x)
            pred=d.full_labels(z[0,:,:h,:w].softmax(0),cases[i])
            score=o.pipe.metrics(pred,a)['mean_foreground_iou']
            assert abs(float(scores[name]['mean_foreground_iou'])-score)<1e-5,(name,score)
            path=output/(name+'.png')
            assert cv2.imwrite(str(path),pred.astype('uint8'))
            assert np.array_equal(pred,cv2.imread(str(path),0))
            base=dict(model=tag,filename=name,exam=row['exam_id'])
            refs={'A1_50':a}
            if name in paired:
                refs.update(A1_49=a,A2_49=o.labels(name,2)[0])
            for label,truth in refs.items():
                values=[boundary_f1(pred==c,truth==c) for c in (1,2,3)]
                borders.append(dict(**base,reference=label,mean=np.mean(values),**dict(zip(CLASSES,values))))
            if arm>=3:
                spatial=net.last_weights[:,:,:((h+7)//8),:((w+7)//8)]
                att=torch.nn.functional.interpolate(spatial,(h,w),mode='bilinear',align_corners=False)[0].cpu().numpy()
                assert np.allclose(att.sum(0),1)
                for c,region in enumerate(('kidney',*CLASSES)):
                    mask=(a[crop]==c) if c else kidney[crop]
                    if mask.any():
                        weights.append(dict(**base,region=region,**dict(zip(SCALES,att[:,mask].mean(1,dtype=float)))))
        print(timing[-1],flush=True)
        del net
    save('inferencia.csv',timing,DEST)
    save('bordas_imagens.csv',borders,DEST)
    save('bordas.csv',list(means(borders,'reference',('mean',*CLASSES))),DEST)
    if weights:
        save('atencao_imagens.csv',weights,DEST)
        save('atencao.csv',list(means(weights,'region',SCALES)),DEST)


if __name__=='__main__':
    evaluate()
