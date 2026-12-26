"""G7: nine-plane perceptual residual MoE on top of frozen G3b/G6g evidence.

The legacy network and checkpoints are never modified. G7a (32 channels)
and G7b (64 channels) differ only in the width of the new trainable path.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .cooperative_moe import capture, block, zero_head, PeerAttention, pool, pooled, pose
from .g7_perception_cuda import perception_maps


class G7Family(nn.Module):
    context = True

    def __init__(self, base, width=32, perception=True, memory=None):
        super().__init__()
        if width not in (32, 64):
            raise ValueError("G7 width must be 32 or 64")
        self.base = base.requires_grad_(False).eval()
        self.memory = memory.requires_grad_(False).eval() if memory is not None else None
        self.width = width
        self.perception = perception
        self.perceptual = nn.Sequential(
            nn.Conv2d(9, width, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, width), nn.GELU(),
        )
        self.context_net = nn.Sequential(block(128 + width + 10, width), block(width, width))
        self.tokens = nn.Sequential(nn.Conv2d(5 * width, width, 1), nn.GELU())
        self.specialists = nn.ModuleList(
            nn.Sequential(block(2 * width + 6, width), block(width, 32)) for _ in range(4)
        )
        self.peer = PeerAttention()
        self.heads = nn.ModuleList(zero_head(32, 5) for _ in range(4))

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        if self.memory is not None:
            self.memory.eval()
        return self

    def forward(self, x, sizes=None, return_aux=False, *, guide, descriptor=None):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected Bx3xHxW legacy input")
        b, _, h, w = x.shape
        sizes = sizes or [(h, w)] * b
        if len(sizes) != b or any(not (0 < a <= h and 0 < c <= w) for a,c in sizes):
            raise ValueError("Invalid native sizes")
        if guide.shape != (b, 7, h, w) or not torch.isfinite(guide).all():
            raise ValueError("Expected finite seven-plane atlas")
        pad = (0, -w % 8, 0, -h % 8)
        x = F.pad(x, pad)
        guide = F.pad(guide.to(x.device, torch.float32), pad)
        k = torch.zeros_like(x[:, 2:3])
        for j, (a, c) in enumerate(sizes):
            k[j, :, :a, :c] = (x[j, 2:3, :a, :c] > .5)
        g = guide.clamp(0, 1) * k
        # Generate maps on each actual crop, never on batch padding.
        planes = x.new_zeros((b, 9, *x.shape[-2:]), dtype=torch.float32)
        if self.perception:
            for j, (a, c) in enumerate(sizes):
                planes[j:j+1, :, :a, :c] = perception_maps(x[j:j+1, :, :a, :c])
        z, fused, experts, gates = capture(self.base, x, sizes, g)
        if self.memory is not None:
            if descriptor is None:
                raise ValueError("G6g memory requires explicit descriptor")
            with torch.no_grad():
                z, _ = self.memory(z, fused, experts, gates, x, g, descriptor)
        occ = pool(k)
        support = g[:, 4:5]
        spatial = torch.cat((g[:, :4]*support, g[:, 4:], pose(k)), 1)
        features = self.context_net(torch.cat((fused.float(), self.perceptual(planes), pool(spatial)), 1))
        regions = pool(g[:, :4]*support)
        tokens = self.tokens(torch.cat([pooled(features, occ)] +
            [pooled(features, regions[:, i:i+1]) for i in range(4)], 1))
        tokens = tokens.expand_as(features)
        local = torch.stack([branch(torch.cat((features, tokens, experts[:, i].float(),
            gates[:, i:i+1].float()), 1)) for i, branch in enumerate(self.specialists)], 1)
        message, peer_local, peer_global = self.peer(local, experts[:, :, 4].float(), occ)
        local = local + message
        delta = 2 * torch.stack([head(local[:, i]) for i, head in enumerate(self.heads)], 1).tanh()
        def up(t):
            return F.interpolate(t, size=x.shape[-2:], mode="bilinear", align_corners=False)
        correction = up((gates[:, :, None] * delta[:, :, :4]).sum(1)) * k
        z = (z.float() + correction)[..., :h, :w]
        aux = dict(binary=up(experts[:, :, 4].float() + delta[:, :, 4]*occ)[..., :h, :w],
                   delta=correction[..., :h, :w], gates=gates, peer_local=peer_local,
                   peer_global=peer_global)
        return (z, aux) if return_aux else z
