"""Paired reader and native cortical audit. Only the fixed validation split is used."""
import hashlib
import cv2
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .export_cortex_probabilities import OUT,DOC,ROOT,SEEDS,SOURCE,o,digest
from .eval_native_experts import contour,boundary_f1,CLASSES

MODELS=("F5","F8")
INDICATORS=["contrast","gradient","residual","cnr","interface_gradient","area","coverage"]
KEYS=["human","F5_iou","F8_iou","F5_agreed_error","F8_agreed_error","F5_entropy","F8_entropy"]
def write(name,rows):
    pd.DataFrame(rows).to_csv(DOC/(name+".csv"),encoding="utf-8-sig",index=False)


def mean(a):
    return float(np.mean(a)) if len(a) else np.nan


def ratio(x,y):
    return float(x/y) if y else np.nan


def metrics(p,t):
    n=p.sum()+t.sum()
    tp=(p&t).sum()
    return dict(dice=ratio(2*tp,n),iou=ratio(tp,n-tp),precision=ratio(tp,p.sum()),
                recall=ratio(tp,t.sum()),area_prediction=int(p.sum()),area_reference=int(t.sum()),
                f1_2px=boundary_f1(p,t))


def entropy(p):
    q=np.clip(p,1e-12,1-1e-12)
    return np.where((p<=0)|(p>=1),0.,-(q*np.log2(q)+(1-q)*np.log2(1-q)))


def auc(labels,scores):
    pos=int(labels.sum())
    ranks=rankdata(scores)
    return ratio(ranks[labels].sum()-pos*(pos+1)/2,pos*(len(labels)-pos))


def dilate(m,r):
    return cv2.dilate(m.astype("uint8"),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))>0


def quality(image,region,a,b,kidney):
    img=image.astype("float32")
    inner=cv2.erode(region.astype("uint8"),np.ones((5,5),"uint8"))>0
    blur=cv2.GaussianBlur(img,(5,5),1.)
    grad=cv2.magnitude(cv2.Sobel(blur,cv2.CV_32F,1,0),cv2.Sobel(blur,cv2.CV_32F,0,1))/8
    signals=img[inner]
    cnr=[]
    edge=[]
    for lab in (a,b):
        cortex=img[lab==1]
        med=img[lab==2]
        cnr.append(abs(cortex.mean()-med.mean())/np.sqrt(cortex.var()+med.var()+1e-8))
        border=dilate(lab==1,2)&dilate(lab==2,2)&inner
        edge.append(mean(grad[border]))
    return dict(contrast=float(np.ptp(np.percentile(signals,[5,95]))),brightness=mean(signals),
        gradient=mean(grad[inner]),residual=mean(abs(img-blur)[inner]),cnr=mean(cnr),
        interface_gradient=mean(edge),area=int(region.sum()),coverage=mean(kidney[region]))


def spatial(prob,mask,region,cortex,other,kidney,near):
    p=prob.mean(0)
    h=entropy(p)
    v=prob.std(0)
    js=np.maximum(0,h-entropy(prob).mean(0))
    disputed=cortex^other
    common=cortex&other
    target=(cortex.astype(float)+other)*.5
    agreed=region&~disputed
    errors=(mask!=cortex).mean(0)
    sel=region&disputed
    summary=dict(disputed_fraction=mean(disputed[region]),agreement_entropy=mean(h[agreed]),
        disputed_entropy=mean(h[sel]),entropy=mean(h[region]),js=mean(js[region]),
        seed_sd=mean(v[region]),disputed_seed_sd=mean(v[sel]),agreement_seed_sd=mean(v[agreed]),
        seed_disagreement=mean((mask.any(0)^mask.all(0))[region]),
        disagreement_auc=auc(disputed[region],h[region]),
        brier_soft=mean(((p-target)**2)[region]),agreed_error=mean(errors[agreed]),
        agreed_error_inside=mean(errors[agreed&kidney]),miss_common=mean(errors[common]),
        common_outside=mean((~kidney)[common]),error_outside_share=ratio(errors[agreed&~kidney].sum(),errors[agreed].sum()),
        error_near_share=ratio(errors[agreed&near].sum(),errors[agreed].sum()),
        agreed_near_error=mean(errors[agreed&near]),agreed_far_error=mean(errors[agreed&~near]),
        mean_vote_disputed=mean(p[sel]),error_entropy=mean(h[agreed&(errors>=2/3)]),
        correct_entropy=mean(h[agreed&(errors<2/3)]))
    summary["error_auc"]=auc(errors[agreed]>=2/3,h[agreed])
    for fraction in (.1,.2):
        # Fractional attribution at tied cutoffs, preserving exactly the requested coverage.
        for key,roi,labels in [("dispute",region,disputed),("error",agreed,errors)]:
            scores=h[roi]
            n=len(scores)
            cutoff=np.partition(scores,n-int(np.ceil(n*fraction)))[n-int(np.ceil(n*fraction))]
            high=scores>cutoff
            tied=scores==cutoff
            selected=high.astype(float)+tied*((fraction*n-high.sum())/tied.sum())
            summary[f"top{int(100*fraction)}_{key}_share"]=ratio((selected*labels[roi]).sum(),labels[roi].sum())
    return summary,h,js


def analyze():
    cv2.setNumThreads(1)
    DOC.mkdir(exist_ok=True,parents=True)
    (OUT/"maps").mkdir(exist_ok=True)
    prob_index=pd.read_csv(OUT/"probabilidades.csv").set_index(["model","filename"])
    annotations=pd.read_csv(ROOT/"F5_s42/annotations.csv")
    ann=annotations[annotations.split=="val"].sort_values("filename")
    assert len(ann)==50 and ann.exam.nunique()==40 and ann.paired.sum()==49
    image_rows,comp,spatial_rows,disputes,confusions=[],[],[],[],[]
    for number,r in enumerate(ann.itertuples(),1):
        name=r.filename
        base=dict(case=f"V{number:02}",filename=name,exam=r.exam,paired=r.paired)
        a,ca,rawa=o.labels(name,1)
        b,cb,rawb=o.labels(name,2)
        assert hashlib.sha256(a.tobytes()).hexdigest()==r.sha256_a
        assert hashlib.sha256(b.tobytes()).hexdigest()==r.sha256_b
        region=ca|cb
        kidney=o.pipe.read_gray(SOURCE/"val"/name)>0
        gray=o.pipe.read_gray(o.FULL/"images"/name)
        c1,c2=a==1,b==1
        assert c1.any() and c2.any() and (a==2).any() and (b==2).any()
        dis=c1^c2
        near=dilate((contour(c1)|contour(c2))>0,2)
        alt=np.where(c1,b,a)
        zones={"outside_other_capsule":dis&~(ca&cb),"medulla":dis&(alt==2),"cec":dis&(alt==3),
               "unlabeled_in_capsule":dis&(alt==0)&ca&cb}
        assert sum(m.sum() for m in zones.values())==dis.sum()
        disputes.append(dict(**base,disputed=int(dis.sum()),near_fraction=mean(near[dis]),
            fraction_renal=mean(dis[region]),a1_only=int((c1&~c2).sum()),a2_only=int((c2&~c1).sum()),
            **{k:int(v.sum()) for k,v in zones.items()}))
        raw=metrics(rawa,rawb)
        img=dict(**base,**quality(gray,region,a,b,kidney),
                 human=metrics(c1,c2)["iou"],raw_human=raw["iou"],
                 raw_dice=raw["dice"],capsule_human=metrics(ca,cb)["iou"],disputed_area=int(dis.sum()))
        structures=[(i+1,label) for i,label in enumerate(CLASSES) if r.paired or i<2]
        for c,label in structures:
            comp.append(dict(**base,structure=label,model="A1",seed=0,reference="A2",**metrics(a==c,b==c)))
        maps=dict(capsule=region,dispute=dis,near=near,common=c1&c2)
        for model in MODELS:
            prob=np.zeros((3,*a.shape),dtype=np.float64)
            masks=[]
            soft=[]
            for j,s in enumerate(SEEDS):
                tag=f"{model}_s{s}"
                rec=prob_index.loc[(tag,name)]
                path=OUT/tag/(name+".npy")
                assert digest(path)==rec.prob_sha256
                prob[j,rec.y:rec.y+rec.h,rec.x:rec.x+rec.w]=np.load(path)
                pred=o.pipe.read_gray(ROOT/"mascaras"/tag/(name+".png"))
                assert pred.shape==a.shape and not pred[~kidney].any()
                masks.append(pred==1)
                for c,label in structures:
                    m=pred==c
                    for ref,truth in (("A1",a),("A2",b)):
                        comp.append(dict(**base,structure=label,model=model,seed=s,reference=ref,**metrics(m,truth==c)))
                    y=.5*((a==c).astype(float)+(b==c))
                    n=m.sum()+y.sum()
                    hit=y[m].sum()
                    iou=ratio(hit,n-hit)
                    comp.append(dict(**base,structure=label,model=model,seed=s,reference="soft",
                        dice=ratio(2*hit,n),iou=iou,precision=ratio(hit,m.sum()),recall=ratio(hit,y.sum())))
                    if c==1:
                        soft.append(iou)
                for ref,truth in (("A1",a),("A2",b)):
                    table=np.bincount((4*truth+pred)[region],minlength=16).reshape(4,4)
                    for idx,count in np.ndenumerate(table):
                        confusions.append(dict(**base,model=model,seed=s,reference=ref,
                                               truth=idx[0],pred=idx[1],pixels=count))
            masks=np.array(masks)
            info,h,js=spatial(prob,masks,region,c1,c2,kidney,near)
            spatial_rows.append(dict(**base,model=model,**info))
            img[model+"_iou"]=mean(soft)
            for key in ("agreed_error","entropy","miss_common","disagreement_auc","seed_sd"):
                img[model+"_"+key]=info[key]
            maps.update({model+"_entropy":h.astype("float32"),model+"_js":js.astype("float32"),
                         model+"_mean":prob.mean(0).astype("float32"),
                         model+"_error":((masks!=c1).sum(0)*(~dis&region)).astype("uint8")})
        np.savez_compressed(OUT/"maps"/(base["case"]+".npz"),**maps)
        image_rows.append(img)
        if number%10==0:
            print(number,flush=True)
    write("imagens",image_rows)
    write("comparacoes",comp)
    write("espacial",spatial_rows)
    write("discordancias",disputes)
    write("confusao",confusions)


if __name__=="__main__":
    analyze()
