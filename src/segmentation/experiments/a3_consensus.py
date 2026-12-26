"""Conservative A1/A2 initialization; disagreement is not a class label."""
import numpy as np
import cv2

def converge(a,ca,b,cb):
    if not (a.shape==b.shape==ca.shape==cb.shape) or a.ndim!=2:
        raise ValueError("Reader geometry differs")
    if not np.isin(a,(0,1,2,3)).all() or not np.isin(b,(0,1,2,3)).all():
        raise ValueError("Invalid reader class")
    ca,cb=ca.astype(bool),cb.astype(bool)
    if np.any((a>0)&~ca) or np.any((b>0)&~cb):
        raise ValueError("Reader labels outside capsule")
    paired=bool(cb.any() and all(np.any(b==c) for c in (1,2,3)))
    if not paired:
        return a.copy(),ca.copy(),np.zeros_like(ca),False
    candidate=ca|cb
    # Agree on the tissue AND its presence in both capsules.
    agreed=np.where((a==b)&ca&cb,a,0).astype(np.uint8)
    disputed=candidate&((a!=b)|(ca!=cb))
    return agreed,candidate,disputed,True

def unresolved(labels,capsule,disputed):
    if not (labels.shape==capsule.shape==disputed.shape):
        raise ValueError("Invalid review geometry")
    return disputed.astype(bool)&capsule.astype(bool)&(labels==0)

def panel(image,a,b,agreed,disputed,paired):
    """Native geometry source panels; colors match Curadoria Web."""
    colors=np.array([[0,0,0],[224,211,0],[61,213,255],[0,145,255]],np.uint8)
    def overlay(labels):
        out=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        active=labels>0
        out[active]=cv2.addWeighted(out,.55,colors[labels],.45,0)[active]
        return out
    views=[overlay(a),overlay(b),overlay(agreed)]
    views[2][disputed]=cv2.addWeighted(views[2],.55,np.full_like(views[2],(220,60,220)),.45,0)[disputed]
    titles=["A1","A2" if paired else "A2 INCOMPLETO","CONCORDANCIA + DIVERGENCIA" if paired else "A1 - SEM CONSENSO"]
    output=[]
    for v,t in zip(views,titles):
        v=cv2.copyMakeBorder(v,36,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
        cv2.putText(v,t,(6,24),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        output.append(v)
    return np.concatenate(output,axis=1)
