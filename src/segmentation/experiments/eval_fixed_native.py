"""Evaluate the previous student unchanged on the new 50 native validation ROIs."""
import json
import torch,cv2
from . import distill_native_inner as d
from .report_native_confidence import RUNS,CAP,DEST
from . import train_oof_resolutions as o


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    root=RUNS[0]
    path=root/'best.pth'
    assert d.digest(path)==json.loads((root/'summary.json').read_text())['sha256']
    cases,inputs,geom=d.read_native(CAP)
    assert [r['input_hash'] for r in geom]==[r['input_hash'] for r in o.read_csv(CAP/'geometry.csv')]
    val=[i for g in o.group_cases(cases,'val') for i in g]
    assert len(val)==50
    sdf={i:torch.from_numpy(o.distances(inputs[i][3].numpy()))[None] for i in val}
    net=o.student().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    scores,rows=d.evaluate(net,cases,inputs,val,sdf)
    o.write_csv(DEST/'filho_fixo.csv',rows)
    (DEST/'filho_fixo.json').write_text(json.dumps(scores,indent=2))
    print(scores)

if __name__=='__main__':
    run()
