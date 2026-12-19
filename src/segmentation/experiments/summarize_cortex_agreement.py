"""Paired cluster bootstrap for reader, model and image-quality contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr
from threadpoolctl import threadpool_limits

DOC=Path("docs/experimentos/concordancia_f5_f8")
OLD=Path("docs/experimentos/f11_f14")
INDICATORS=["contrast","gradient","residual","cnr","interface_gradient","area","coverage"]
OUTCOMES=["human","F5_iou","F8_iou","F5_agreed_error","F8_agreed_error","F5_entropy","F8_entropy"]
MODELS=("F5","F8")


def read(name):
    return pd.read_csv(DOC/(name+".csv"))


def save(name,rows):
    pd.DataFrame(rows).to_csv(DOC/(name+".csv"),index=False,encoding="utf-8-sig")


def weights(exam,n=10000):
    names,idx=np.unique(exam,return_inverse=True)
    k=len(names)
    counts=np.random.default_rng(42).multinomial(k,np.full(k,1/k),size=n)[:,idx]
    return counts/counts.sum(1,keepdims=True)


def estimate(y,exam):
    y=np.asarray(y,dtype=float)
    ok=np.isfinite(y)
    ids=np.asarray(exam)[ok]
    y=y[ok]
    if not len(y):
        return dict(n=0)
    w=weights(ids)
    lo,hi=np.quantile(w@y,[.025,.975])
    return dict(n=len(y),exams=len(set(ids)),mean=y.mean(),sd=y.std(ddof=1),median=np.median(y),
                p025=lo,p975=hi)


def ranks(x,w):
    # Midranks recomputed in each weighted bootstrap sample, including ties.
    pair=(x[:,None]>x[None,:]).astype(float)+.5*(x[:,None]==x[None,:])
    r=w@pair.T
    r-=(w*r).sum(1,keepdims=True)
    return r


def corr(a,b,w):
    denom=np.sqrt((w*a*a).sum(1)*(w*b*b).sum(1))
    return np.divide((w*a*b).sum(1),denom,out=np.full(len(w),np.nan),where=denom>0)


def regress(a,b,w):
    return a-b*((w*a*b).sum(1,keepdims=True)/(w*b*b).sum(1,keepdims=True))


def assoc(df,x,y):
    tab=df[[x,y,"exam"]+([] if x=="area" else ["area"])].dropna()
    n=len(tab)
    w=np.vstack([np.full(n,1/n),weights(tab.exam,5000)])
    a,b=ranks(tab[x].to_numpy(),w),ranks(tab[y].to_numpy(),w)
    coef=corr(a,b,w)
    assert np.isclose(coef[0],spearmanr(tab[x],tab[y]).statistic)
    l,h=np.nanquantile(coef[1:],[.025,.975])
    item=dict(feature=x,outcome=y,n=n,exams=tab.exam.nunique(),rho=coef[0],p025=l,p975=h)
    if x!="area":
        area=ranks(tab.area.to_numpy(),w)
        adjusted=corr(regress(a,area,w),regress(b,area,w),w)
        l,h=np.nanquantile(adjusted[1:],[.025,.975])
        item.update(partial_area=adjusted[0],partial_low=l,partial_high=h)
    return item


@threadpool_limits.wrap(limits=1)
def summarize():
    images=read("imagens")
    spatial=read("espacial")
    comp=read("comparacoes")
    dis=read("discordancias")
    assert len(images)==50 and len(spatial)==100 and len(comp)==19*(49*3+2)
    assert np.isfinite(images[[k for k in INDICATORS+OUTCOMES if k!="interface_gradient"]]).all().all()
    sam=comp.groupby(["case","exam","paired","structure","model","reference"],as_index=False).mean(numeric_only=True)
    save("comparacoes_imagem",sam)
    outputs=[]
    for cohort,part in [("all50",sam[sam.structure=="cortex"]),("paired49",sam[sam.paired==1])]:
        for (structure,m,r),t in part.groupby(["structure","model","reference"]):
            for k in ("iou","dice","recall","precision","f1_2px"):
                if t[k].notna().any():
                    outputs.append(dict(cohort=cohort,structure=structure,model=m,reference=r,
                                        metric=k,**estimate(t[k],t.exam)))
    save("concordancia",outputs)
    # Independent check against the previously selected validation scores.
    old=pd.read_csv(OLD/"comparacao_sementes.csv")
    for row in outputs:
        if row["model"] in MODELS and row["metric"] in ("dice","iou") and row["cohort"]=="paired49":
            ref=row["reference"]+"_49"
            key=("central_echo_complex" if row["structure"]=="cec" else row["structure"])+"_"+row["metric"]
            prev=old[(old.model==row["model"])&(old.reference==ref)][key].item()
            assert abs(prev-row["mean"])<1e-6,(prev,row)
    comparisons=[]
    for label,g in sam[sam.structure=="cortex"].groupby("structure"):
        for k in ("dice","iou","f1_2px"):
            q=g.pivot(index=["case","exam"],columns=["model","reference"],values=k)
            reader=q["A1","A2"]
            symmetric={model:(q[model,"A1"]+q[model,"A2"])/2 for model in MODELS}
            for model in MODELS:
                diffs={"both_readers":symmetric[model],"vs_human":symmetric[model]-reader,
                       "A1_minus_A2":q[model,"A1"]-q[model,"A2"]}
                for desc,d in diffs.items():
                    comparisons.append(dict(model=model,contrast=desc,metric=k,**estimate(d,q.index.get_level_values(1))))
            for ref in ("A1","A2","both_readers","soft"):
                if ref=="soft" and k=="f1_2px":
                    continue
                diff=symmetric["F8"]-symmetric["F5"] if ref=="both_readers" else q["F8",ref]-q["F5",ref]
                comparisons.append(dict(model="F8-F5",contrast=ref,metric=k,**estimate(diff,q.index.get_level_values(1))))
    save("contrastes_cortex",comparisons)
    results=[]
    for m,t in spatial.groupby("model"):
        for key in t.columns[5:]:
            results.append(dict(model=m,metric=key,**estimate(t[key],t.exam)))
        for v1,v2 in [("disputed_entropy","agreement_entropy"),("disputed_seed_sd","agreement_seed_sd"),
                      ("agreed_near_error","agreed_far_error")]:
            results.append(dict(model=m,metric=v1+"-minus-"+v2,**estimate(t[v1]-t[v2],t.exam)))
    save("espacial_resumo",results)
    disp=[]
    for k in ("outside_other_capsule","medulla","cec","unlabeled_in_capsule","a1_only","a2_only"):
        disp.append(dict(zone=k,pooled=dis[k].sum()/dis.disputed.sum(),**estimate(dis[k]/dis.disputed,dis.exam)))
    for k in ("near_fraction","fraction_renal"):
        disp.append(dict(zone=k,**estimate(dis[k],dis.exam)))
    save("discordancias_resumo",disp)
    quality=[assoc(images,x,y) for x in INDICATORS for y in OUTCOMES]
    quality.extend(assoc(images,"human",y) for y in OUTCOMES[1:])
    save("associacoes",quality)
    quantiles=[]
    for k in INDICATORS:
        ordered=images.dropna(subset=[k]).sort_values(k)
        groups=np.array_split(ordered.index.to_numpy(),3)
        for level,ix in enumerate(groups,1):
            t=images.loc[ix]
            quantiles.append(dict(feature=k,tertile=level,n=len(t),low=t[k].min(),high=t[k].max(),
                                  **t[OUTCOMES].mean().to_dict()))
    save("tercis",quantiles)
    images["joint_error"]=(images.F5_agreed_error+images.F8_agreed_error)/2
    images["F8_minus_F5"]=images.F8_iou-images.F5_iou
    save("revisao",images.sort_values("joint_error",ascending=False))
    print("Checked",len(comp),"comparisons",len(images),"images",len(quality),"correlations")


if __name__=="__main__":
    summarize()
