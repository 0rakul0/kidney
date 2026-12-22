"""G6h.2a: inspect sealed training histories without changing model selection."""
import argparse
from pathlib import Path
import math

ROOT = Path('results/family_g_11')
BASE = 'G6g_individual'
ARMS = ('G6h1_legacy', 'G6h1_masked')
SEEDS = (42, 123, 2026)
METRICS = ('cortex_iou', 'medulla_iou', 'central_echo_complex_iou', 'mean_foreground_iou')


def inspect_history(history, baseline, summary, guard=.005):
    rows = sorted(history, key=lambda r: int(r['epoch']))
    if not rows or [int(r['epoch']) for r in rows] != list(range(len(rows))):
        raise ValueError('Missing or duplicated epochs')
    best = -1.; selected = None; gains = []; blocked = []; allowed_gains = []
    for r in rows:
        epoch = int(r['epoch']); score = {k:float(r[k]) for k in METRICS}
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in score.values()):
            raise ValueError('Invalid IoU')
        if epoch == 0 and any(abs(score[k]-float(baseline[k])) > 1e-8 for k in METRICS):
            raise ValueError('Epoch zero differs from baseline')
        allowed = all(score[k] >= float(baseline[k])-guard-1e-12 for k in METRICS[1:3])
        if int(r['admissible']) != int(allowed): raise ValueError('Guard replay mismatch')
        gain = score['cortex_iou']-float(baseline['cortex_iou'])
        if epoch and gain > 1e-12:
            gains.append(epoch)
            (allowed_gains if allowed else blocked).append(epoch)
        if allowed and score['cortex_iou'] > best:
            best=score['cortex_iou']; selected=epoch
        if int(r['best_epoch']) != selected: raise ValueError('Selection history mismatch')
    if selected != int(summary['epoch']) or any(abs(float(rows[selected][k])-float(summary[k])) > 1e-8 for k in METRICS):
        raise ValueError('Selected checkpoint differs from history')
    trained = rows[1:]
    losses = [float(r['loss']) for r in trained]
    if not all(math.isfinite(v) for v in losses): raise ValueError('Invalid training loss')
    peak = max(trained, key=lambda r:float(r['cortex_iou'])) if trained else rows[0]
    if not trained: status='no_training_epochs'
    elif selected: status='admissible_checkpoint_selected'
    elif blocked and not allowed_gains: status='cortical_gain_blocked_by_guard'
    elif not gains: status='no_positive_cortical_iou_gain'
    else: status='numerical_tie_or_review_needed'
    return dict(selected_epoch=selected,epochs_run=len(rows)-1,unconstrained_best_epoch=int(peak['epoch']),
                unconstrained_cortex_delta_pp=100*(float(peak['cortex_iou'])-float(baseline['cortex_iou'])),
                peak_medulla_delta_pp=100*(float(peak['medulla_iou'])-float(baseline['medulla_iou'])),
                peak_cec_delta_pp=100*(float(peak['central_echo_complex_iou'])-float(baseline['central_echo_complex_iou'])),
                epochs_with_gain=len(gains),gain_epochs_blocked=len(blocked),gain_epochs_admissible=len(allowed_gains),
                first_loss=losses[0] if losses else None,last_loss=losses[-1] if losses else None,status=status)


def main():
    from . import h1_cortical_audit as a, h1b_cortical_audit as b
    import cv2
    import numpy as np
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'diagnostic_g6h2a')
    out=p.parse_args().output
    report=ROOT/'report_42_123_2026'; seal=b.verify_seal(report); protocol=a.load(report/'protocol.json')
    if protocol['seeds']!=list(SEEDS) or protocol['models']!=[BASE,*ARMS] or protocol['test_access'] is not False:
        raise ValueError('Unexpected G6h1 report')
    for name,sha in protocol['code_sha256'].items():
        if Path(name).name!=name or a.digest(Path(__file__).with_name(name))!=sha: raise ValueError('Changed training source: '+name)
    h1b=Path('results/family_h_02'); hp=a.load(h1b/'protocol.json')
    if a.digest(h1b/'protocol.json')!=protocol['h1b_sha256'] or a.digest(h1b/'sources.csv')!=hp['outputs']['sources.csv']:
        raise ValueError('Changed H1b sources')
    sources={(r['model'],int(r['seed']),r['filename']):r['mask_sha256'] for r in a.read(h1b/'sources.csv')}
    rows=[]; histories=[]; masks=[]
    for seed in SEEDS:
        base=Path('results/family_g_10')/f'{BASE}_s{seed}'
        prior=next(r for r in hp['runs'] if r['model']==BASE and r['seed']==seed)
        if b.verify_seal(base)!=prior['run_seal_sha256']: raise ValueError('Changed G6g archive')
        names={f for m,s,f in sources if m==BASE and s==seed}
        if len(names)!=50: raise ValueError('Unexpected validation names')
        for mode in ARMS:
            folder=ROOT/f'{mode}_s{seed}'; run_seal=b.verify_seal(folder)
            if dict(model=mode,seed=seed,seal_sha256=run_seal) not in protocol['runs']: raise ValueError('Run not in report')
            pp=a.load(folder/'protocol.json'); ss=a.load(folder/'summary.json'); history=a.read(folder/'history.csv')
            if pp['model']!=mode or pp['seed']!=seed or pp['test_access'] is not False or a.digest(folder/'best.pth')!=ss['sha256']:
                raise ValueError('Invalid run metadata')
            row=inspect_history(history,pp['baseline'],ss)
            if {p.name for p in (folder/'masks').glob('*.png')}!=names: raise ValueError('Changed validation mask cohort')
            changed=0; pixels=0
            for name in sorted(names):
                x=cv2.imread(str(base/'exports'/'masks'/name),cv2.IMREAD_GRAYSCALE); y=cv2.imread(str(folder/'masks'/name),cv2.IMREAD_GRAYSCALE)
                if x is None or y is None or x.shape!=y.shape or a.bytes_hash(x)!=sources[BASE,seed,name] or not np.isin(y,[0,1,2,3]).all():
                    raise ValueError('Invalid archived mask: '+name)
                n=int(np.count_nonzero(x!=y)); changed+=int(n>0); pixels+=n
                masks.append(dict(model=mode,seed=seed,filename=name,changed_pixels=n))
            rows.append(dict(model=mode,seed=seed,**row,changed_images=changed,changed_pixels=pixels))
            histories.extend(dict(model=mode,seed=seed,**r) for r in history)
    meta=dict(test_access=False,exploratory=True,report_seal_sha256=seal,code_sha256=a.digest(Path(__file__)),
              purpose='diagnostic only; no checkpoint promotion or new training')
    if out.exists():
        if a.load(out/'protocol.json')!=meta: raise ValueError('Existing diagnostic protocol changed')
        b.verify_seal(out); print('Verified',out); return
    tmp=out.with_name(out.name+'.building'); tmp.mkdir(parents=True,exist_ok=False)
    for name,table in [('diagnosis.csv',rows),('history.csv',histories),('mask_changes.csv',masks)]: a.write(tmp/name,table)
    (tmp/'protocol.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    (tmp/'complete.json').write_text(json.dumps({'sha256':{p.name:a.digest(p) for p in sorted(tmp.iterdir())}},indent=2),encoding='utf-8')
    tmp.rename(out)
    for r in rows: print(r,flush=True)
    print('G6h.2a:',out)


if __name__=='__main__': main()
