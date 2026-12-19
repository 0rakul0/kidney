"""G0 native hard masks vs both readers and their fractional votes."""
import numpy as np
import cv2
from .g0_manual import OUT,DOC,SEEDS,cases,ARMS,SCENARIOS,MODES,o,read,save,boundary_f1
from .cortex_agreement import spatial,dilate,contour

CLASSES=("cortex","medulla","cec")


def measures(pred,truth):
    # A fractional reference is the mean of both one-hot annotations.
    area=float(truth.sum())
    size=int(pred.sum())
    hit=float(truth[pred].sum())
    return dict(dice=2*hit/max(1e-8,area+size),iou=hit/max(1e-8,area+size-hit),
                precision=hit/max(1,size),recall=hit/max(1e-8,area),
                pred_pixels=size,ref_pixels=area,tp=hit,fp=size-hit,fn=area-hit)


def measured():
    cv2.setNumThreads(1)
    details,spatials,recovery,cap=[],[],[],[]
    geo={(r["case"],r["mode"]):r for r in read(DOC/"geometria.csv")}
    for base,img,a,b,masks,votes in cases():
        union=masks["votes"]
        domain=union|masks["pred"]
        ys,xs=np.where(domain)
        sl=np.s_[max(0,ys.min()-4):ys.max()+5,max(0,xs.min()-4):xs.max()+5]
        a,b=a[sl],b[sl]
        ca,cb=a==1,b==1
        common=ca&cb
        near=dilate((contour(ca)|contour(cb))>0,2)
        outside=common&~masks["pred"][sl]
        for mode in SCENARIOS:
            K=masks[mode][sl]
            U=union[sl]
            cap.append(dict(**base,mode=mode,coverage=float(K[U].mean()),capsule_area=int(K.sum()),
                common_area=int(common.sum()),common_outside=int((common&~K).sum()),
                common_miss_fraction=float((~K)[common].mean()) if common.any() else np.nan,
                false_extra=int((K&~U).sum())))
        for arm in ARMS:
            old={}
            for mode in SCENARIOS:
                source="votes" if mode=="strict" else mode
                probs,hard=[],[]
                for seed in SEEDS:
                    tag=f"F{arm}_s{seed}"
                    folder=OUT/tag
                    key=base["case"]
                    pred=o.pipe.read_gray(folder/mode/(key+".png"))
                    assert pred.shape==img.shape and not pred[~masks[mode]].any() and pred.max()<=3
                    pred=pred[sl]
                    new=pred==1
                    if mode=="pred":
                        old[seed]=new
                    if mode=="strict":
                        assert np.array_equal(pred,np.where(masks["strict"][sl],
                            o.pipe.read_gray(folder/"votes"/(key+".png"))[sl],0))
                    g=geo[key,source]
                    y,x,h,w=(int(g[k]) for k in ("y","x","h","w"))
                    prob=np.zeros(img.shape,dtype=np.float32)
                    prob[y:y+h,x:x+w]=np.load(folder/source/(key+".npy"))
                    prob[~masks[mode]]=0.
                    probs.append(prob[sl].astype(float))
                    hard.append(new)
                    hdr=dict(**base,model=f"F{arm}",seed=seed,mode=mode)
                    gain=int((common&~old[seed]&new).sum())
                    loss=int((common&old[seed]&~new).sum())
                    recovery.append(dict(**hdr,common=int(common.sum()),outside=int(outside.sum()),
                        recovered_outside=int((outside&new).sum()),gained=gain,lost=loss,net=gain-loss,
                        false_positive_agreed=int((new&~ca&~cb).sum())))
                    for idx,label in enumerate(CLASSES,1):
                        if idx==3 and not base["paired"]:
                            continue
                        aa,bb=a==idx,b==idx
                        p=pred==idx
                        f1=boundary_f1(p,aa)
                        f2=boundary_f1(p,bb)
                        for reader,t,edge in (("A1",aa,f1),("A2",bb,f2),("soft",.5*(aa.astype(float)+bb),.5*(f1+f2))):
                            details.append(dict(**hdr,reference=reader,structure=label,
                                contour_f1_2px=edge,**measures(p,t)))
                info,_,_=spatial(np.stack(probs),np.stack(hard),union[sl],ca,cb,masks[mode][sl],near)
                spatials.append(dict(**base,model=f"F{arm}",mode=mode,**info))
        if len(cap)%50==0:
            print(base["case"],flush=True)
    assert len(details)==(49*3+2)*6*5*3 and len(spatials)==500
    for name,records in [("metricas",details),("espacial",spatials),("recuperacao",recovery),("capsulas",cap)]:
        save(name+".csv",records,DOC)


if __name__=="__main__":
    measured()
