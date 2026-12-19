"""Matched G0 analysis with a bootstrap at examination level."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .g0_manual import DOC,OUT,ARMS,SEEDS,MODES,SCENARIOS,ROOT,RUNS
from .summarize_cortex_agreement import weights
from .g0_measurements import CLASSES

METRICS=["dice","iou","precision","recall","contour_f1_2px"]
COHORTS=("cortex50","paired49","distinct46")
KEYS=["model","reference","structure","mode","case","exam","paired","identical"]


def write(name,t):
    pd.DataFrame(t).to_csv(DOC/(name+".csv"),index=False,encoding="utf-8-sig")


def data(name):
    return pd.read_csv(DOC/(name+".csv"))


def enrich(df):
    readers=df[df["mode"].isin(["A1","A2"])]
    keys=[k for k in KEYS if k!="mode"]+["seed"]
    manual=readers.groupby(keys,as_index=False)[METRICS].mean().assign(mode="manual_mean")
    return pd.concat([df,manual],ignore_index=True)


def split(df,scope):
    if scope=="paired49":
        return df[df.paired==1]
    return df[(df.structure=="cortex") & ((df.identical==0) if scope=="distinct46" else True)]


def summary(df):
    table=[]
    contrasts=[]
    key=["model","reference","structure"]
    for group,t in df.groupby(key):
        t=t.sort_values(["mode","case","seed"])
        hdr=dict(zip(key,group))
        base=t[t["mode"]=="pred"]
        ref=base[METRICS].to_numpy().reshape(-1,3,len(METRICS))
        exam=base.exam.to_numpy()[::3]
        w=weights(exam)
        for mode,sel in t.groupby("mode"):
            assert sel[["case","seed"]].reset_index(drop=True).equals(base[["case","seed"]].reset_index(drop=True))
            values=sel[METRICS].to_numpy().reshape(ref.shape)
            meta=dict(**hdr,mode=mode,n=len(exam),exams=len(set(exam)))
            row=meta.copy()
            for j,k in enumerate(METRICS):
                per=values[:,:,j].mean(0)
                row[k]=float(per.mean())
                row[k+"_sd"]=float(per.std(ddof=1))
            table.append(row)
            if mode=="pred":
                continue
            diff=values-ref
            avg=diff.mean(1)
            lo,hi=np.quantile(w@avg,[.025,.975],axis=0)
            for j,k in enumerate(METRICS):
                contrasts.append(dict(**meta,metric=k,delta=avg[:,j].mean(),p025=lo[j],p975=hi[j],
                      positive_images=int((avg[:,j]>1e-10).sum()),negative_images=int((avg[:,j]<-1e-10).sum()),
                      positive_seeds=int((diff[:,:,j].mean(0)>0).sum())))
    return table,contrasts


def cross(df):
    single=df[(df.structure=="cortex")&df.reference.isin(["A1","A2"])]
    parts=[]
    for kind,sel in [("cross",single[(single["mode"]!=single.reference)&single["mode"].isin(["A1","A2"])]),
                     ("same",single[single["mode"]==single.reference]),("pred",single[single["mode"]=="pred"])]:
        parts.append(sel.groupby(["model","case","exam","paired","identical","seed"],as_index=False)[METRICS].mean()
                     .assign(mode=kind,reference="symmetric",structure="cortex"))
    return pd.concat(parts)


def audit(df):
    old=pd.read_csv("docs/experimentos/concordancia_f5_f8/comparacoes.csv")
    pred=df[df["mode"]=="pred"]
    idx=["case","seed","model","reference","structure"]
    matched=pred.merge(old,on=idx,validate="1:1")
    assert len(matched)==len(pred)==2682
    for k in ("iou","dice"):
        assert np.allclose(matched[k+"_x"],matched[k+"_y"],atol=1e-9)
    for k,sub in df[df.identical==1].groupby(["model","case","reference","structure","seed"]):
        assert sub[sub["mode"]!="pred"].iou.nunique()==1
    losses=[]
    times=[]
    for arm in ARMS:
        for seed in SEEDS:
            tag=f"F{arm}_s{seed}"
            folder=OUT/tag
            raw=pd.read_csv(folder/"losses.csv")
            losses.append(raw)
            times.append(pd.read_csv(folder/"inference.csv"))
            import json
            epoch=json.loads((folder/"checkpoint.json").read_text())["epoch"]
            check=pd.read_csv(RUNS[tag]/f"val_{epoch}.csv")
            join=raw[(raw["mode"]=="pred")&(raw.reader=="A1")].merge(check,on="filename",validate="1:1")
            assert len(join)==50
            for metric in ["dice","focal","boundary","combined","cortex_tversky"]:
                assert np.allclose(join[metric+"_x"],join[metric+"_y"],atol=1e-5)
    lt=pd.concat(losses)
    inf=pd.concat(times)
    assert len(lt)==2376 and len(inf)==1200
    write("perdas",lt)
    write("perdas_resumo",lt.groupby(["model","mode","reader"],as_index=False)[["dice","focal","boundary","combined","cortex_tversky"]].mean())
    write("inferencia",inf)
    write("inferencia_resumo",inf.groupby(["model","mode"],as_index=False).agg(
        median_ms=("ms","median"),p90_ms=("ms",lambda v:v.quantile(.9)),peak_mib=("peak_mib","max")))


@threadpool_limits.wrap(limits=1)
def main():
    df=data("metricas")
    audit(df)
    t=enrich(df)
    t=t[KEYS+["seed"]+METRICS]
    assert np.isfinite(t[METRICS]).all().all()
    tables=[]
    intervals=[]
    by_seed=[]
    for scope in COHORTS:
        sub=split(t,scope)
        if scope=="paired49":
            macro=sub.groupby([k for k in KEYS if k!="structure"]+["seed"],as_index=False)[METRICS].mean()
            sub=pd.concat([sub,macro.assign(structure="macro")])
        if scope=="cortex50":
            sub=pd.concat([sub,cross(df)])
        means,ci=summary(sub)
        tables.extend(dict(cohort=scope,**row) for row in means)
        intervals.extend(dict(cohort=scope,**row) for row in ci)
        by_seed.append(sub.groupby(["model","reference","structure","mode","seed"],as_index=False)[METRICS].mean().assign(cohort=scope))
    write("resumo",tables)
    write("contrastes",intervals)
    write("sementes",pd.concat(by_seed))
    write("por_imagem",t.groupby(KEYS,as_index=False)[METRICS].mean())
    soft=t[(t.reference=="soft")&(t.structure=="cortex")]
    cov=data("capsulas").query("mode == 'pred'").set_index("case").coverage
    priority=soft.groupby(["case","exam","model","mode"],as_index=False).iou.mean()
    priority=priority.pivot(index=["case","exam","model"],columns="mode",values="iou").reset_index()
    priority["coverage"]=priority.case.map(cov)
    priority["delta"]=priority.votes-priority.pred
    priority["tertile"]=priority.case.map(pd.Series(np.repeat([1,2,3],[17,17,16]),index=cov.sort_values().index))
    priority["filename"]=priority.case.map(df.drop_duplicates("case").set_index("case").filename)
    write("revisao",priority.sort_values("delta",ascending=False))
    slices=[]
    for (model,tertile),g in priority.groupby(["model","tertile"]):
        lo,hi=np.quantile(weights(g.exam)@g.delta.to_numpy(),[.025,.975])
        slices.append(dict(model=model,tertile=tertile,n=len(g),exams=g.exam.nunique(),low=g.coverage.min(),
             high=g.coverage.max(),pred=g.pred.mean(),votes=g.votes.mean(),delta=g.delta.mean(),p025=lo,p975=hi))
    write("cobertura",slices)
    write("espacial_resumo",data("espacial").groupby(["model","mode"],as_index=False).mean(numeric_only=True))
    rec=data("recuperacao").groupby(["model","mode"],as_index=False)[["common","outside","recovered_outside","gained","lost","net","false_positive_agreed"]].sum()
    rec["recovered_fraction"]=rec.recovered_outside/rec.outside
    write("recuperacao_resumo",rec)
    print("Verified 300 historical masks and scores, 1200 forwards,",len(df),"comparisons,",len(intervals),"contrasts")


if __name__=="__main__":
    main()
