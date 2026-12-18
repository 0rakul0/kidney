"""Report matched native soft Tversky runs with the prior consensus controls."""
import json
from pathlib import Path
from .report_human_consensus import collect,read,digest,save

DEST=Path('docs/experimentos/tversky_consenso')
METHODS={5:'anotador1',7:'consenso',9:'fn65',10:'fn80',11:'fn95'}
RUNS={i:Path(f'results/distill_native_{i:02}') for i in METHODS}
BETA={9:.65,10:.8,11:.95}


def report():
    collect(RUNS,DEST,METHODS)
    models=[]
    for i,p in RUNS.items():
        if not (p/'summary.json').exists():
            continue
        summary=json.loads((p/'summary.json').read_text())
        protocol=json.loads((p/'protocol.json').read_text())
        if i in BETA:
            assert protocol['tversky_fn']==BETA[i] and protocol['tversky_target']=='soft'
            assert protocol['cortex_weight']==.30
            assert protocol['human']=='soft' and protocol['resolution']=='native'
            assert abs(protocol['tversky_fp']+BETA[i]-1)<1e-8
            base=json.loads((RUNS[7]/'protocol.json').read_text())
            for field in ('batch','epochs','lr','weight_decay','temperature','distillation_weight','seed','confidence','selection'):
                assert base[field]==protocol[field]
            for f in ('reader2_0.csv','soft_0.csv'):
                assert digest(p/f)==digest(RUNS[7]/f)
        history=read(p/'history.csv')
        assert len(history)==6 and int(max(history[1:],key=lambda x:float(x['mean_foreground_iou']))['epoch'])==summary['epoch']
        if i>=7:
            assert len(list(p.glob('epoch_*.pth')))==6
            for row in history[1:]:
                expected=float(row['train_dice_loss'])+.5*float(row['train_kl'])+protocol['cortex_weight']*float(row['train_cortex_tversky'])
                assert abs(expected-float(row['train_objective']))<1e-5
        models.append(dict(model=METHODS[i],run=i,beta=BETA.get(i),alpha=round(1-BETA[i],2) if i in BETA else None,
                           weight=protocol['cortex_weight'],**summary))
    save('modelos.csv',models,DEST)
    for row in models:
        print(row['model'],row['epoch'],*[round(row[k],6) for k in ('mean_foreground_iou','cortex_iou','cortex_recall','cortex_precision')])

if __name__=='__main__':
    report()
