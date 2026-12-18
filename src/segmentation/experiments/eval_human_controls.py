"""Evaluate archived weights on both readers without altering the original outputs."""
import json
from pathlib import Path
import torch,cv2
from . import distill_native_inner as d
from . import human_consensus as h
from . import train_oof_resolutions as o

BASE=Path('results/human_consensus_controls')
SOURCE=Path('results/native_capsule_04')

def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    BASE.mkdir(exist_ok=False)
    cases,inputs,geom=d.read_native(SOURCE)
    o.write_csv(BASE/'geometry.csv',geom)
    assert d.digest(BASE/'geometry.csv')==d.digest(Path('results/distill_native_05/geometry.csv'))
    extra,paired=h.prepare(cases,BASE)
    val=[i for g in o.group_cases(cases,'val') for i in g]
    sdf={i:torch.from_numpy(o.distances(inputs[i][3].numpy()))[None] for i in val}
    for ident in (5,6,2):
        src=Path(f'results/distill_native_0{ident}')
        stats=json.loads((src/'summary.json').read_text())
        assert stats['sha256']==d.digest(src/'best.pth')
        net=o.student(src/'best.pth').to(memory_format=torch.channels_last)
        out=BASE/src.name
        out.mkdir()
        epoch=stats['epoch']
        scores,rows=d.evaluate(net,cases,inputs,val,sdf,(extra,paired,out,epoch,[],[]))
        expected=stats if ident!=2 else o.read_csv(Path('docs/experimentos/cortex_nativo/fixo.csv'))[-1]
        assert abs(scores['mean_foreground_iou']-float(expected['mean_foreground_iou']))<1e-5
        o.write_csv(out/f'val_{epoch}.csv',rows)
        (out/'scores.json').write_text(json.dumps(scores,indent=2))
        print(ident,scores['mean_foreground_iou'],flush=True)

if __name__=='__main__':
    main()
