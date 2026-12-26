"""Deterministic perceptual maps from the original image and predicted capsule."""
import cv2
import numpy as np
import torch

def perception_maps(x):
    result=[]
    for sample in x.detach().float().cpu().numpy():
        k=(sample[2]>.5).astype(np.uint8)
        a=sample[0]
        values=a[k>0]
        lo,hi=np.percentile(values,[1,99]) if values.size else (0,1)
        u=np.uint8(np.clip((a-lo)/max(float(hi-lo),1e-6),0,1)*255)
        f=u.astype(np.float32)/255
        contrast=cv2.createCLAHE(2.,(8,8)).apply(u).astype(np.float32)/255
        gx=cv2.Sobel(f,-1,1,0); gy=cv2.Sobel(f,-1,0,1)
        grad=np.clip(np.hypot(gx,gy)/4,0,1)
        entropy=np.zeros_like(f)
        for i in range(8):
            q=cv2.blur(((u//32)==i).astype(np.float32),(7,7))
            entropy-=q*np.log2(np.maximum(q,1e-8))/3
        pad=np.pad(u,1,mode='edge'); h,w=u.shape
        lbp=np.zeros_like(f)
        for j,(dy,dx) in enumerate(((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))):
            lbp+=(pad[dy:dy+h,dx:dx+w]>=u)*(2**j/255)
        dist=cv2.distanceTransform(k,cv2.DIST_L2,5)
        dist/=max(float(dist.max()),1.)
        smooth=cv2.bilateralFilter(f,5,.1,3)
        var=np.maximum(cv2.blur(f*f,(7,7))-cv2.blur(f,(7,7))**2,0)
        result.append(np.stack((f,contrast,k,grad,entropy,lbp,dist,smooth,var))*k)
    return torch.as_tensor(np.stack(result),device=x.device,dtype=torch.float32)
