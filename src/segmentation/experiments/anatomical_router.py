"""Non-invasive spatial guidance for existing FamilyF F5/F8 checkpoints."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .anatomical_atlas import project


def pack(guides, shape, device, flip=False):
    """Pack native maps in exactly the same grid and augmentation as collate."""
    result = torch.zeros((len(guides), 5, *shape), dtype=torch.float32)
    for j, g in enumerate(guides):
        g = torch.as_tensor(g, dtype=torch.float32)
        if g.ndim != 3 or g.shape[0] != 5:
            raise ValueError("Expected five atlas planes")
        h, w = g.shape[-2:]
        result[j, :, :h, :w] = g.flip(-1) if flip else g
    return result.to(device)


def router_bias(guide, logits, alpha):
    """Use confidence-weighted 8x8 routing cells, matching Hybrid's grid."""
    if guide.ndim != 4 or guide.shape[:2] != (len(logits), 5) or logits.shape[1] != 4:
        raise ValueError("Incompatible atlas or router")
    gh, gw = logits.shape[-2:]
    h, w = guide.shape[-2:]
    if (gh, gw) != ((h + 7) // 8, (w + 7) // 8):
        raise ValueError("Atlas and router must share the native grid")
    g = guide.float()
    conf = g[:, 4:5].clamp(0, 1)
    edge = .5 * g[:, 3:4].clamp(0, 1)
    prior = torch.cat((g[:, :3] * (1 - edge), edge), dim=1)
    # Unknown pixels and padding contribute neither prior nor confidence.
    mass = F.avg_pool2d(F.pad(prior * conf, (0, 8 * gw - w, 0, 8 * gh - h)), 8, 8)
    support = F.avg_pool2d(F.pad(conf, (0, 8 * gw - w, 0, 8 * gh - h)), 8, 8)
    total = mass.sum(1, keepdim=True)
    p = torch.where(total > 1e-7, mass / total.clamp_min(1e-7), .25)
    # Smooth all four classes; anatomy is a guide, not a hard restriction.
    p = .95 * p + .05 / 4
    log = p.log()
    return float(alpha) * support * (log - log.mean(1, keepdim=True))


class AtlasGuided(nn.Module):
    """Preserve the original backbone, scale attention, specialists and weights.

    Only the four router logits are biased. The hook is scoped to this forward
    (single-process sequential experiment; not a concurrent inference server).
    A missing/uncertain atlas or alpha=0 is exactly the original forward.
    """
    context = True

    def __init__(self, base, atlas, alpha=.5):
        super().__init__()
        if base.arm not in (5, 8):
            raise ValueError("Use a matched F5 or F8 model")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        self.base = base
        self.atlas = atlas
        self.alpha = float(alpha)

    def forward(self, x, sizes=None, return_aux=False, guide=None):
        if sizes is None:
            sizes = [tuple(x.shape[-2:])] * len(x)
        if self.alpha == 0:
            return self.base(x, sizes, return_aux=return_aux)
        if guide is None:
            if self.training:
                raise ValueError("Training requires explicit out-of-fold atlas maps")
            masks = (x[:, 2] > .5).detach().cpu().numpy()
            guide = pack([project(m[:h, :w], self.atlas) for m, (h, w) in zip(masks, sizes)],
                         x.shape[-2:], x.device)
        if tuple(guide.shape) != (len(x), 5, *x.shape[-2:]):
            raise ValueError("Guide must match padded native image shape")
        guide = guide.to(device=x.device, dtype=torch.float32)
        # Protect against malformed or spatially misplaced guides.
        guide = torch.cat((guide[:, :4], guide[:, 4:5] * (x[:, 2:3] > .5)), 1)
        router = self.base.encoder.router
        def apply(_module, _inputs, output):
            return output.float() + router_bias(guide, output, self.alpha)
        handle = router.register_forward_hook(apply)
        try:
            return self.base(x, sizes, return_aux=return_aux)
        finally:
            handle.remove()


def predict_atlas(guide):
    """G1: atlas-only segmentation; lack of support is an abstention (class 0)."""
    g = np.asarray(guide)
    return np.where(g[4] > 1e-6, g[:3].argmax(0) + 1, 0).astype(np.uint8)
