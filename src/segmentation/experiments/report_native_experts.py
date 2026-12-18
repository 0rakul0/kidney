"""Compare best validation checkpoints and retain the full trajectories."""
from pathlib import Path
import json
from .report_human_consensus import collect, read, save

ROOT=Path('results/native_experts_01')
DEST=Path('docs/experimentos/especialistas_nativos')
RUNS=[Path('results/distill_native_07')]+[ROOT/f'E{i}' for i in range(1,6)]


def report():
    runs={7+i:p for i,p in enumerate(RUNS) if (p/'summary.json').exists()}
    collect(runs,DEST,{i:f'E{i-7}' for i in runs})
    records=[]
    for key,p in runs.items():
        summary=json.loads((p/'summary.json').read_text())
        curve=read(p/'history.csv')
        assert [int(row['epoch']) for row in curve]==list(range(6))
        assert int(max(curve,key=lambda r:float(r['mean_foreground_iou']))['epoch'])==summary['epoch']
        records.append(dict(model=f'E{key-7}',checkpoint_MB=(p/'best.pth').stat().st_size/1e6,
                            **summary))
    save('modelos.csv',records,DEST)
    if len(records)==6:
        for file,n in [('epocas',180),('imagens',8892),('treino',36),('comparacao',30),('diferencas',990)]:
            assert len(read(DEST/f'{file}.csv'))==n


if __name__=='__main__':
    report()
