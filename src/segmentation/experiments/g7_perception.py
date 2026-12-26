"""Nine deterministic perception maps; input intensity is not a clinical descriptor."""
import cv2
import numpy as np
import torch

CHANNELS=("intensity","clahe","capsule","gradient","entropy","lbp","depth","bilateral","variance")

def perception_maps(x):
    if x.ndim!=4 or x.shape[1]!=3 or not len(x) or not torch.isfinite(x).all():
        raise ValueError("Expected finite Bx3xHxW input")
    result=[]
    for sample in x.detach().float().cpu().numpy():
        k=(sample[2]>.5).astype(np.uint8)
        if not k.any():
            result.append(np.zeros((9,*k.shape),np.float32))
            continue
        a=sample[0]
        lo,hi=np.percentile(a[k>0],[1,99])
        u=np.uint8(np.clip((a-lo)/max(float(hi-lo),1e-6),0,1)*255)
        u[k==0]=0
        f=u.astype(np.float32)/255
        contrast=cv2.createCLAHE(2.,(8,8)).apply(u).astype(np.float32)/255
        gx=cv2.Sobel(f,-1,1,0); gy=cv2.Sobel(f,-1,0,1)
        grad=np.clip(np.hypot(gx,gy)/4,0,1)
        entropy=np.zeros_like(f)
        mass=cv2.blur(k.astype(np.float32),(7,7)).clip(1e-8)
        for i in range(8):
            q=cv2.blur(((u//32==i)&(k>0)).astype(np.float32),(7,7))/mass
            entropy-=q*np.log2(np.maximum(q,1e-8))/3
        pad=np.pad(u,1,mode="edge"); h,w=u.shape
        lbp=np.zeros_like(f)
        for j,(dy,dx) in enumerate(((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))):
            lbp+=(pad[dy:dy+h,dx:dx+w]>=u)*(2**j/255)
        dist=cv2.distanceTransform(np.pad(k,1),cv2.DIST_L2,5)[1:-1,1:-1]
        dist/=max(float(dist.max()),1.)
        smooth=cv2.bilateralFilter(f,5,.1,3)
        mean=cv2.blur(f,(7,7))/mass
        var=np.maximum(cv2.blur(f*f,(7,7))/mass-mean**2,0)
        result.append(np.clip(np.stack((f,contrast,k,grad,entropy,lbp,dist,smooth,var)),0,1)*k)
    return torch.as_tensor(np.stack(result),device=x.device,dtype=torch.float32)
