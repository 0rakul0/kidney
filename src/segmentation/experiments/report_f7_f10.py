"""Audit all trials, compute seed statistics and paired validation contrasts."""
import argparse
import csv
import json
from pathlib import Path
from itertools import combinations
import numpy as np
from .run_f7_f10 import ARMS,SEEDS,ROOT
from .train_family_f import EarlyStop
from .report_human_consensus import collect,read,save,digest
from .report_family_f import verify

DEST=Path("docs/experimentos/f7_f10")
RUNS={f"F{a}_s{s}":ROOT/f"F{a}_s{s}" for a in ARMS for s in SEEDS}


def summarize(filename,group,columns=None,*,DEST=DEST,ARMS=ARMS):
    rows=read(DEST/f"{filename}.csv")
    stats=[]
    for arm in ARMS:
        for key in sorted({r[group] for r in rows}):
            sub=[r for r in rows if r[group]==key and r["model"].split("_")[0]==f"F{arm}"]
            assert len(sub)==len(SEEDS)
            rec={"model":f"F{arm}",group:key,"seeds":len(sub)}
            for k in columns or sub[0].keys():
                if k in ("model",group,"n","exams") or not sub[0][k]:
                    continue
                values=np.array([float(r[k]) for r in sub])
                rec[k]=values.mean()
                rec[k+"_sd"]=values.std(ddof=1)
            stats.append(rec)
    save(filename+"_sementes.csv",stats,DEST)


def paired(DEST=DEST,ARMS=ARMS):
    # Average matched seed scores for each image before resampling examinations.
    selected={r["model"]:r["epoch"] for r in read(DEST/"modelos.csv")}
    groups={}
    with (DEST/"imagens.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if selected[r["model"]]!=r["epoch"]:
                continue
            arm=r["model"].split("_")[0]
            names=groups.setdefault(r["reference"],{}).setdefault(arm,{})
            names.setdefault((r["exam"],r["filename"]),[]).append(r)
    results=[]
    for cohort,models in groups.items():
        label=next(iter(models))
        keys=sorted(models[label])
        cols=[k for k,v in models[label][keys[0]][0].items() if v and k not in
              ("model","epoch","reference","filename","exam")]
        tables={}
        for model,table in models.items():
            assert sorted(table)==keys and all(len(v)==3 for v in table.values())
            tables[model]=np.array([[[float(r[k]) for k in cols] for r in table[name]] for name in keys])
        exams=sorted({name[0] for name in keys})
        n=len(exams)
        counts=np.random.default_rng(42).multinomial(n,np.ones(n)/n,10000)
        weights=counts[:,[exams.index(name[0]) for name in keys]].astype(float)
        weights/=weights.sum(1,keepdims=True)
        for first,last in combinations(tables,2):
            diff=tables[last]-tables[first]
            deltas=diff.mean(0)
            lo,hi=np.quantile(weights@diff.mean(1),[.025,.975],axis=0)
            for i,k in enumerate(cols):
                results.append(dict(control=first,model=last,reference=cohort,metric=k,
                                    delta=deltas[:,i].mean(),sd=deltas[:,i].std(ddof=1),
                                    positive_seeds=int((deltas[:,i]>0).sum()),p025=lo[i],p975=hi[i]))
    assert len(results)==66*len(ARMS)*(len(ARMS)-1)//2
    save("contrastes.csv",results,DEST)


def report(RUNS=RUNS,DEST=DEST,ARMS=ARMS):
    DEST.mkdir(parents=True,exist_ok=True)
    trials=[]
    epochs=0
    for tag,p in RUNS.items():
        chosen=json.loads((p/"summary.json").read_text())
        history=read(p/"history.csv")
        meta=json.loads((p/"protocol.json").read_text())
        assert tag==f"F{meta['arm']}_s{meta['seed']}"
        assert digest(p/"best.pth")==chosen["sha256"]
        assert 1<=chosen["epochs_run"]==len(history)-1<=30
        stop=EarlyStop()
        for i,r in enumerate(history):
            assert int(r["epoch"])==i
            if i:
                assert all(np.isfinite(float(v)) for v in r.values())
                stopped=stop.update(float(r["mean_foreground_iou"]))
                assert stopped==bool(int(r["early_stop"])) and int(r["stale"])==stop.stale
                assert not stopped or i==len(history)-1
        assert stopped or i==30
        assert int(max(history[1:],key=lambda r:float(r["mean_foreground_iou"]))["epoch"])==chosen["epoch"]
        epochs+=len(history)
        trials.append(dict(model=tag,checkpoint_MB=(p/"best.pth").stat().st_size/1e6,**chosen))
    save("modelos.csv",trials,DEST)
    collect(dict(enumerate(RUNS.values(),7)),DEST,dict(enumerate(RUNS,7)))
    assert len(read(DEST/"treino.csv"))==epochs
    assert len(read(DEST/"epocas.csv"))==epochs*5
    summarize("comparacao","reference",DEST=DEST,ARMS=ARMS)
    paired(DEST,ARMS)
    print(epochs-len(RUNS),"training epochs",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    report()
    if args.verify:
        verify(RUNS,ROOT,DEST)
        for name,group in [("bordas","reference"),("atencao","region"),("roteador","region")]:
            summarize(name,group)
