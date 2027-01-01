"""Experimental B-mode preview, not calibrated acoustic deconvolution."""
import math
import numpy as np

DEFAULT_SIGMA, DEFAULT_K, DEFAULT_STRENGTH = 1., .02, .5

def validate_parameters(sigma, k, strength):
    sigma,k,strength=map(float,(sigma,k,strength))
    if not all(math.isfinite(v) for v in (sigma,k,strength)) or not (
        .3<=sigma<=3 and .001<=k<=.2 and 0<=strength<=1):
        raise ValueError("Parametros Wiener fora dos limites")
    return sigma,k,strength

def parameters_from_query(query):
    return validate_parameters(query.get("sigma",[DEFAULT_SIGMA])[0],
        query.get("k",[DEFAULT_K])[0],query.get("strength",[DEFAULT_STRENGTH])[0])

def wiener_preview(image,sigma=DEFAULT_SIGMA,k=DEFAULT_K,strength=DEFAULT_STRENGTH):
    """Native-size uint8 preview, never mutate source. Sigma in display pixels."""
    sigma,k,strength=validate_parameters(sigma,k,strength)
    image=np.asarray(image)
    if image.ndim!=2 or image.dtype!=np.uint8 or not image.size or image.size>4_000_000:
        raise ValueError("Esperada imagem uint8 2D de ate 4 milhoes de pixels")
    if strength==0:
        return image.copy()
    p=12
    a=np.pad(image.astype(np.float32)/255,p,mode="edge")
    fy=np.fft.fftfreq(a.shape[0])[:,None]
    fx=np.fft.rfftfreq(a.shape[1])[None,:]
    h=np.exp(-2*np.pi**2*sigma**2*(fx**2+fy**2))
    # DC-normalized regularized inverse, preserving constant images.
    gain=(1+k)*h/(h**2+k)
    r=np.fft.irfft2(np.fft.rfft2(a)*gain,s=a.shape)
    out=a+strength*(r-a)
    return np.rint(np.clip(out[p:-p,p:-p],0,1)*255).astype(np.uint8)
