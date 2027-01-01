"""Aligned spatial-frequency channels for B-mode; supports CPU/CUDA."""
import math
import torch
import torch.nn.functional as F
from ..spectral import validate_parameters, DEFAULT_SIGMA, DEFAULT_K, DEFAULT_STRENGTH

CHANNELS=("wiener_preview","spectral_low","spectral_mid_signed","spectral_high_signed")

def spectral_maps(image,sigma=DEFAULT_SIGMA,k=DEFAULT_K,strength=DEFAULT_STRENGTH):
    sigma,k,strength=validate_parameters(sigma,k,strength)
    if image.ndim!=4 or image.shape[1]!=1 or not image.numel():
        raise ValueError("Expected Bx1xHxW")
    x=image.float()
    if not torch.isfinite(x).all() or (x<0).any() or (x>1).any():
        raise ValueError("Expected finite intensity in [0,1]")
    p=12
    a=F.pad(x,(p,p,p,p),mode="replicate")
    h,w=a.shape[-2:]
    fy=torch.fft.fftfreq(h,device=x.device)[:,None]
    fx=torch.fft.rfftfreq(w,device=x.device)[None,:]
    r2=fy.square()+fx.square()
    spec=torch.fft.rfft2(a)
    def gaussian(s):
        return (-2*math.pi**2*s**2*r2).exp()
    def apply(gain):
        return torch.fft.irfft2(spec*gain,s=(h,w))[...,p:-p,p:-p]
    psf=gaussian(sigma)
    restored=apply((1+k)*psf/(psf.square()+k))
    fine,coarse=apply(gaussian(1.)),apply(gaussian(3.))
    return torch.cat((x+strength*(restored-x),coarse,.5+.5*(fine-coarse),
                      .5+.5*(x-fine)),1).clamp(0,1)
