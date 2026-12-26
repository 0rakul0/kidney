"""Device-native G7 perception v2. No NumPy, OpenCV or host image copies.

Clipped tiled CDF and exact Euclidean distance are defined in torch; they
are not advertised as bit-identical to the legacy OpenCV implementation.
"""
import torch
import torch.nn.functional as F

CHANNELS=("intensity","tile_clipped_cdf","capsule","gradient","entropy",
          "lbp","euclidean_depth","bilateral","variance")


def tiled_contrast(u):
    # One histogram per tile, with clipped counts and bilinear LUT blending.
    h,w=u.shape
    th,tw=(h+7)//8,(w+7)//8
    gh,gw=(h+th-1)//th,(w+tw-1)//tw
    p=F.pad(u[None,None].float(),(0,gw*tw-w,0,gh*th-h),mode="replicate")[0,0].long()
    tiles=p.reshape(gh,th,gw,tw).permute(0,2,1,3).reshape(gh*gw,-1)
    hist=torch.zeros((gh*gw,256),device=u.device,dtype=torch.int32)
    hist.scatter_add_(1,tiles,torch.ones_like(tiles,dtype=torch.int32))
    limit=max(1,int(2*th*tw/256))
    excess=(hist-limit).clamp_min(0).sum(1,keepdim=True)
    bins=torch.arange(256,device=u.device)[None]
    hist=hist.clamp_max(limit)+excess//256+(bins<excess%256)
    lut=(hist.cumsum(1).float()/(th*tw)).reshape(gh,gw,256)
    yy=torch.arange(h,device=u.device).float()/th-.5
    xx=torch.arange(w,device=u.device).float()/tw-.5
    y0=yy.floor().long(); x0=xx.floor().long()
    wy=(yy-y0)[:,None]; wx=(xx-x0)[None,:]
    a=y0.clamp(0,gh-1); b=(y0+1).clamp(0,gh-1)
    c=x0.clamp(0,gw-1); d=(x0+1).clamp(0,gw-1)
    top=lut[a[:,None],c[None,:],u]*(1-wx)+lut[a[:,None],d[None,:],u]*wx
    bot=lut[b[:,None],c[None,:],u]*(1-wx)+lut[b[:,None],d[None,:],u]*wx
    return top*(1-wy)+bot*wy


def euclidean_depth(k):
    # Exact separable squared EDT. Pad with background for full masks.
    # Chunk the vertical reduction to bound the temporary GPU allocation.
    mask=F.pad(k,(1,1,1,1),value=False)
    h,w=mask.shape
    x=torch.arange(w,device=k.device,dtype=torch.float32)[None].expand(h,w)
    left=torch.where(~mask,x,-float("inf")).cummax(1).values
    right=torch.where(~mask,x,float("inf")).flip(1).cummin(1).values.flip(1)
    horizontal=torch.minimum(x-left,right-x).square()
    y=torch.arange(h,device=k.device,dtype=torch.float32)
    step=max(1,min(h,2_000_000//(h*w)))
    parts=[]
    for start in range(0,h,step):
        offset=(y[start:start+step,None]-y[None,:]).square()
        parts.append((horizontal[None]+offset[:,:,None]).amin(1))
    dist=torch.cat(parts).sqrt()[1:-1,1:-1]
    return dist/dist.amax().clamp_min(1)


def avg(a):
    return F.avg_pool2d(a[None,None],7,1,3,count_include_pad=True)[0,0]


@torch.no_grad()
def perception_maps(x):
    if x.ndim!=4 or x.shape[1]!=3 or not len(x) or min(x.shape[-2:])<1:
        raise ValueError("Expected Bx3xHxW input")
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite perception input")
    result=[]
    for sample in x.detach().float():
        a=sample[0]; k=sample[2]>.5
        # Empty masks remain zero without moving image data to the host.
        values=a[k]
        if values.numel()==0:
            result.append(a.new_zeros((9,*a.shape)))
            continue
        # Sort on-device, then interpolate the same percentile definition.
        v=values.sort().values
        q=a.new_tensor([.01,.99])*(v.numel()-1)
        i=q.floor().long()
        lo,hi=(v[i]+(v[(i+1).clamp_max(v.numel()-1)]-v[i])*(q-i)).unbind()
        u=(((a-lo)/(hi-lo).clamp_min(1e-6)).clamp(0,1)*255).long()*k
        f=u.float()/255
        contrast=tiled_contrast(u)
        padded=F.pad(f[None,None],(1,1,1,1),mode="replicate")
        kernel=f.new_tensor([[-1,0,1],[-2,0,2],[-1,0,1]])
        grad=F.conv2d(padded,torch.stack((kernel,kernel.T))[:,None])[0]
        grad=(grad.square().sum(0).sqrt()/4).clamp(0,1)
        mass=avg(k.float()).clamp_min(1e-8)
        entropy=torch.zeros_like(f)
        for i in range(8):
            prob=avg(((u//32==i)&k).float())/mass
            entropy-=prob*prob.clamp_min(1e-8).log2()/3
        h,w=f.shape
        lbp=torch.zeros_like(f)
        p=padded[0,0]
        for i,(dy,dx) in enumerate(((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))):
            lbp+=(p[dy:dy+h,dx:dx+w]>=f)*(2**i/255)
        depth=euclidean_depth(k)
        pf=F.pad(f,(2,2,2,2))
        pk=F.pad(k,(2,2,2,2))
        total=torch.zeros_like(f); weight=torch.zeros_like(f)
        for dy in range(-2,3):
            for dx in range(-2,3):
                if dx*dx+dy*dy>4:
                    continue
                v=pf[dy+2:dy+2+h,dx+2:dx+2+w]
                valid=pk[dy+2:dy+2+h,dx+2:dx+2+w]
                z=(-(v-f).square()/.02-(dx*dx+dy*dy)/18).exp()*valid
                total+=z*v; weight+=z
        smooth=total/weight.clamp_min(1e-8)
        var=(avg(f.square())/mass-(avg(f)/mass).square()).clamp_min(0)
        result.append(torch.stack((f,contrast,k.float(),grad,entropy,lbp,depth,smooth,var)).clamp(0,1)*k)
    return torch.stack(result)
