"""Audit polygon identity and rerun matched cortical estimates with sensitivity subsets."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .summarize_cortex_agreement import read,save,estimate,assoc,MODELS,INDICATORS,Path

@threadpool_limits.wrap(limits=1)
def main():
    images=read("imagens")
    path=Path("dataset_aumentado/fontes/kidneyUS_images_25_june_2025")
    a,b=[pd.read_csv(path/f"reviewed_labels_{i}.csv").fillna("") for i in (1,2)]
    def poly(t,n):
        rows=t[t.filename==n]
        assert len(rows)>0
        return sorted(zip(rows.region_attributes,rows.region_shape_attributes))
    images["identical"]=[poly(a,n)==poly(b,n) for n in images.filename]
    assert (images.identical==(images.human==1)).all()
    assert images.identical.sum()==4
    save("auditoria_fontes",images[["case","filename","exam","paired","identical","raw_human","human","raw_dice"]])
    cmp=read("comparacoes_imagem")
    sp=read("espacial")
    wide=cmp[cmp.structure=="cortex"].pivot(index="case",columns=["model","reference"],values="iou")
    for m in MODELS:
        images[m+"_mean_hard"]=images.case.map((wide[m,"A1"]+wide[m,"A2"])/2)
        images[m+"_minus_human"]=images[m+"_mean_hard"]-images.human
        images[m+"_gap"]=images.case.map(wide[m,"A1"]-wide[m,"A2"])
    images["F8_minus_F5"]=images.F8_iou-images.F5_iou
    save("analise_pareada",images)
    quality=[]
    summary=[]
    for cohort,group in [("all50",images),("distinct46",images[~images.identical]),
                         ("complete49",images[images.paired==1]),("distinct_complete45",images[(images.paired==1)&~images.identical])]:
        for metric in ["human","raw_human","raw_dice","F8_minus_F5"]+[m+k for m in MODELS for k in
            ("_iou","_mean_hard","_minus_human","_gap","_agreed_error","_miss_common")]:
            summary.append(dict(cohort=cohort,metric=metric,**estimate(group[metric],group.exam)))
        for m in MODELS:
            subset=sp[(sp.model==m)&sp.case.isin(group.case)]
            for key in ("agreement_entropy","disputed_entropy","disagreement_auc","error_auc","top20_dispute_share",
                        "top20_error_share","error_outside_share","common_outside"):
                summary.append(dict(cohort=cohort,metric=m+"_"+key,**estimate(subset[key],subset.exam)))
        if cohort=="distinct46":
            for x in INDICATORS+["human"]:
                for y in ("F5_iou","F8_iou","human"):
                    if x!=y:
                        quality.append(assoc(group,x,y))
    save("sensibilidade",summary)
    save("associacoes_distintas",quality)
    # Leave each examination out to identify influential clusters.
    deleted=[]
    for e in images.exam.unique():
        subset=images[images.exam!=e]
        deleted.append(dict(exam_removed=e,n=len(subset),**subset[["human","F5_iou","F8_iou",
            "F8_minus_F5","F5_minus_human","F8_minus_human"]].mean().to_dict()))
    save("influencia_exames",deleted)


if __name__=="__main__":
    main()
