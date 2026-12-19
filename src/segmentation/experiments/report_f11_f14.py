"""Compare repeated F5, archived F8 and four cortical variants at matched seeds."""
from pathlib import Path
import json
import numpy as np
import torch
from .run_f11_f14 import ROOT,SEEDS
from .run_f7_f10 import ROOT as PREVIOUS
from .report_f7_f10 import report, summarize
from .report_family_f import verify,save,read,o
from .cortex_trials import distance_map,edge_target

DEST=Path("docs/experimentos/f11_f14")
ARMS=(5,8,11,12,13,14)
RUNS={f"F{a}_s{s}":(PREVIOUS if a==8 else ROOT)/f"F{a}_s{s}" for a in ARMS for s in SEEDS}


def audit_heads(tag,item,case,aux):
    row,_,kidney,a,crop=case
    name=row["filename"]
    b=o.labels(name,2)[0][crop].copy()
    b[~kidney[crop]]=0
    b=torch.from_numpy(b)
    h,w=b.shape
    result=dict(model=tag,filename=name,exam=row["exam_id"])
    if "distance" in aux:
        target,weights=distance_map(item,b)
        pred=torch.nn.functional.softplus(aux["distance"][0,:h,:w].cpu())
        if weights.sum()>0:
            result["normalized_mae"]=float(((pred-target).abs()*weights).sum()/weights.sum())
    if "cortical_edge" in aux:
        valid=torch.ones_like(b[None],dtype=torch.bool)
        target=.5*(edge_target(item[3:4],valid)+edge_target(b[None],valid))[0,0]
        pred=aux["cortical_edge"][0,:h,:w].cpu()>0
        result["edge_dice"]=float(2*(pred*target).sum()/(target.sum()+pred.sum()).clamp_min(1))
    return result


def main():
    for tag,p in RUNS.items():
        m=json.loads((p/"protocol.json").read_text())
        assert all(m[k]==v for k,v in dict(epochs=30,patience=5,min_delta=.001,batch=2,
            resolution="native",human="soft",lr=.0003,weight_decay=.01,temperature=2,
            distillation_weight=.5,expert_weight=.1,balance_weight=0.,
            router_weight=0. if tag.startswith("F5_") else .1).items())
    report(RUNS,DEST,ARMS)
    heads=[]
    verify(RUNS,ROOT,DEST,lambda *args:heads.append(audit_heads(*args)))
    assert len(heads)==9*49
    save("auxiliares_imagens.csv",heads,DEST)
    aux=[]
    for tag in RUNS:
        for metric in ("normalized_mae","edge_dice"):
            values=[r[metric] for r in heads if r["model"]==tag and metric in r]
            if values:
                aux.append(dict(model=tag,metric=metric,n=len(values),mean=np.mean(values)))
    save("auxiliares.csv",aux,DEST)
    for name,group in [("bordas","reference"),("atencao","region"),("roteador","region")]:
        summarize(name,group,DEST=DEST,ARMS=ARMS)
    timings=read(DEST/"inferencia_imagens.csv")
    scores=read(DEST/"comparacao_sementes.csv")
    costs=read(DEST/"modelos.csv")
    table=[]
    for arm in ARMS:
        tag=f"F{arm}"
        row=next(r for r in scores if r["model"]==tag and r["reference"]=="soft_49")
        times=[float(r["ms"]) for r in timings if r["model"].startswith(tag+"_")]
        runs=[r for r in costs if r["model"].startswith(tag+"_")]
        assert len(times)==150 and len(runs)==3
        table.append(dict(**row,parameters=runs[0]["parameters"],MB=runs[0]["checkpoint_MB"],
            median_ms=np.median(times),p90_ms=np.percentile(times,90),
            training_epochs=sum(int(r["epochs_run"]) for r in runs)))
    save("resumo.csv",table,DEST)


if __name__=="__main__":
    main()
