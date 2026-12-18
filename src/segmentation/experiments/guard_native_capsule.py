"""Conservative recovery. Retain the raw mask for implausibly large expansions."""
import shutil,json
from pathlib import Path
import numpy as np
import cv2
from .recover_native_capsule import OUT as FIRST,RAW,BASE,o,d
from .review_native_confidence import generate,review

OUT=FIRST.with_name('native_capsule_04')

def guard(old,new):
    return old.mean()>=.01 and new.sum()>2*old.sum()

def run():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=False)
    for f in FIRST.glob('fold*'):
        shutil.copy(f,OUT)
    for split in ['train','val']:
        (OUT/split).mkdir()
    p=json.loads((FIRST/'protocol.json').read_text())
    p['guard']='retain original if >=1% of image and candidate >2x original area'
    (OUT/'protocol.json').write_text(json.dumps(p,indent=2))
    raw={r['filename']:r for r in o.read_csv(RAW/'capsule.csv')}
    rows=o.read_csv(FIRST/'capsule.csv')
    for r in rows:
        name=r['filename']
        path=Path(r['split'])/name
        a,b=[o.pipe.read_gray(root/path)>0 for root in [RAW,FIRST]]
        r['guard']=int(guard(a,b))
        if r['guard']:
            r['action']='guard'
            for key in raw[name]:
                if key in r and key not in ('ms','fold','split','filename'):
                    r[key]=raw[name][key]
            b=a
        r['changed']=int(not np.array_equal(b,o.pipe.read_gray(BASE/path)>0))
        assert cv2.imwrite(str(OUT/path),b.astype('uint8')*255)
    o.write_csv(OUT/'capsule.csv',rows)
    o.load_cases(OUT)
    generate(OUT)
    review(OUT,BASE/'pseudomasks',33)

if __name__=='__main__':
    run()
