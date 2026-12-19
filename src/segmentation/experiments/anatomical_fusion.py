"""G3b/G4: explicit native-grid fusion for the existing F5/F8 architecture."""
import math
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .anatomical_router import router_bias
from .scale_experts import scale_view


def geometry(capsule):
    """Dimensionless depth and centroid distance, derived from predicted capsule only."""
    k = np.asarray(capsule, dtype=bool)
    out = np.zeros((2, *k.shape), np.float32)
    if not k.any():
        return out
    depth = cv2.distanceTransform(np.pad(k.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    out[0] = depth / max(float(depth.max()), 1e-6)
    y, x = np.where(k)
    r = np.hypot(y - y.mean(), x - x.mean())
    out[1, y, x] = r / max(float(r.max()), 1e-6)
    return out


def pack_guides(guides, shape, device, flip=False):
    out = torch.zeros((len(guides), 7, *shape), dtype=torch.float32)
    for j, guide in enumerate(guides):
        g = torch.as_tensor(guide, dtype=torch.float32)
        if g.ndim != 3 or g.shape[0] != 7 or any(a > b for a,b in zip(g.shape[-2:], shape)):
            raise ValueError("Expected seven native atlas/geometry planes")
        h, w = g.shape[-2:]
        out[j, :, :h, :w] = g.flip(-1) if flip else g
    return out.to(device)


def conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                         nn.GroupNorm(8, cout), nn.GELU())


class AnatomicalFusion(nn.Module):
    """Independent encoder, spatial attention and zero-initialized residual."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(conv(7, 16), conv(16, 32), conv(32, 64))
        self.attention = nn.Conv2d(128 + 64, 1, 1)
        self.residual = nn.Conv2d(64, 128, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, visual, guide):
        conf = guide[:, 4:5]
        anatomical = self.encoder(torch.cat((guide[:, :4] * conf, conf, guide[:, 5:]), 1))
        support = F.avg_pool2d(conf, 8, 8)
        if anatomical.shape[-2:] != visual.shape[-2:] or support.shape[-2:] != visual.shape[-2:]:
            raise ValueError("Anatomical and visual grids differ")
        attention = self.attention(torch.cat((visual, anatomical), 1)).float().sigmoid() * support
        delta = self.residual(anatomical) * attention
        return visual + delta.to(visual.dtype), attention


class GuidedFamily(nn.Module):
    """Same F5/F8 modules; G3b biases the router, G4 additionally fuses features.

    Uses an explicit guide for every forward, including validation and inference.
    No mutable hooks; the original FamilyF and Hybrid classes remain unchanged.
    """
    context = True

    def __init__(self, base, variant="G3b", alpha=.5):
        super().__init__()
        if base.arm not in (5, 8) or variant not in ("G3b", "G4"):
            raise ValueError("Expected F5/F8 and G3b/G4")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        self.base, self.variant, self.alpha = base, variant, float(alpha)
        self.fusion = AnatomicalFusion() if variant == "G4" else None

    def forward(self, x, sizes=None, return_aux=False, *, guide=None):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected the original three F-family input channels")
        h, w = x.shape[-2:]
        sizes = sizes or [(h, w)] * len(x)
        if len(sizes) != len(x) or any(not (0 < a <= h and 0 < b <= w) for a,b in sizes):
            raise ValueError("Invalid native sizes")
        if guide is None or tuple(guide.shape) != (len(x), 7, h, w):
            raise ValueError("Explicit seven-plane guide required")
        guide = guide.to(device=x.device, dtype=torch.float32)
        # Ignore both outside-kidney pixels and batch padding.
        valid = torch.zeros_like(x[:, 2:3], dtype=torch.bool)
        for j, (a,b) in enumerate(sizes):
            valid[j, :, :a, :b] = x[j, 2:3, :a, :b] > .5
        guide = guide.clamp(0, 1) * valid
        padding = (0, -w % 8, 0, -h % 8)
        x, g = F.pad(x, padding), F.pad(guide, padding)
        enc = self.base.encoder
        detail = enc.detail(x)
        native = enc.native(detail)
        levels = []
        for i, side in enumerate((256, 384, 512)):
            view = torch.cat([scale_view(x[j:j+1], size, side) for j, size in enumerate(sizes)])
            feat = (enc.views[i].forward_features(view) if i < 2 else
                    enc.swin.forward_features(view).permute(0,3,1,2))
            feat = enc.proj[i](feat)
            aligned = []
            for j, (a,b) in enumerate(sizes):
                gh, gw = (a+7)//8, (b+7)//8
                f = F.interpolate(feat[j:j+1], size=(gh,gw), mode="bilinear", align_corners=False)
                aligned.append(F.pad(f, (0,native.shape[-1]-gw,0,native.shape[-2]-gh)))
            levels.append(torch.cat(aligned))
        levels.append(native)
        fused = enc.concat(torch.cat(levels, 1)) + enc.cross(torch.stack(levels,1))
        aux = {}
        if self.fusion is not None:
            fused, attention = self.fusion(fused, g)
            if return_aux:
                aux["atlas_attention"] = attention
        features = torch.cat((detail, F.interpolate(fused, size=detail.shape[-2:], mode="bilinear", align_corners=False)), 1)
        z = enc.decode(features)
        logits = enc.router(fused).float()
        if self.alpha:
            logits = logits + router_bias(g[:, :5], logits, self.alpha)
        weights = logits.softmax(1)
        if enc.inspect:
            enc.route_weights = weights.detach()
        experts = torch.stack([branch(fused) for branch in enc.experts], 1)
        residual = (weights[:,:,None] * experts[:,:,:4]).sum(1)
        z = z + F.interpolate(residual, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if return_aux:
            aux["binary"] = F.interpolate(experts[:,:,4].float(), size=x.shape[-2:], mode="bilinear", align_corners=False)[...,:h,:w]
            if self.base.arm >= 7:
                aux["gates"] = weights
        z = z[...,:h,:w]
        return (z, aux) if return_aux else z
