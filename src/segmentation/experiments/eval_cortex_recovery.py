"""Evaluate the same checkpoint on 3 sets of native masks."""
from pathlib import Path
import json
import torch,cv2
from . import distill_native_inner as d
from . import train_oof_resolutions as o

DEST=Path('docs/experimentos/cortex_nativo')
DEST.mkdir(exist_ok=True,parents=True)

def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    path=Path('results/distill_native_02/best.pth')
    assert d.digest(path)==json.loads(path.with_name('summary.json').read_text())['sha256']
    net=o.student().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    all_scores=[]
    for k in [2,3,4]:
        cap=Path(f'results/native_capsule_0{k}')
        assert d.digest(cap/'folds.csv')==d.digest(Path('results/cortex_full_oof/folds.csv'))
        cases=[]
        for r in o.read_csv(cap/'folds.csv'):
            if r['split']!='val':
                continue
            name=r['filename']
            img=o.pipe.read_gray(o.FULL/'images'/name)
            mask=o.pipe.read_gray(cap/'val'/name)>0
            cases.append((r,img,mask,o.labels(name)[0],o.dimensions(mask)[0]))
        inputs=[o.preprocess(c,0) for c in cases]
        val=[i for g in o.group_cases(cases,'val') for i in g]
        assert len(val)==50
        sdf={i:torch.from_numpy(o.distances(inputs[i][3].numpy()))[None] for i in val}
        scores,rows=d.evaluate(net,cases,inputs,val,sdf)
        o.write_csv(DEST/f'fixo_0{k}.csv',rows)
        all_scores.append(dict(capsule=k,**scores))
        print(k,scores['mean_foreground_iou'],scores['cortex_iou'],flush=True)
    o.write_csv(DEST/'fixo.csv',all_scores)
    assert abs(all_scores[0]['mean_foreground_iou']-.55158445)<.00001

if __name__=='__main__':
    run()
