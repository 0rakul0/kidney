"""MAT-UNet reconstruction from Diagnostics 15 (2025), 1978, Figs 1–5."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(cin, cout, k=3, groups=1, gate=False):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k//2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        nn.Sigmoid() if gate else nn.ReLU(inplace=True),
    )


class MCPAM(nn.Module):
    """Stage input Y gates the output X, equations 7–9."""
    def __init__(self, cin, cout):
        super().__init__()
        self.gate = nn.Sequential(conv(cin, cout), conv(cout, cout, 7),
                                  conv(cout, cout, 7, gate=True))

    def forward(self, x, y):
        return x * self.gate(y)


class Stage(nn.Module):
    def __init__(self, cin, cout, decoder=False):
        super().__init__()
        if cin == 1:
            blocks = [conv(1, cout)] + [conv(cout, cout) for _ in range(3)]
        else:
            blocks = [conv(cin, cin, groups=cin), conv(cin, cin, groups=4)]
            if decoder:
                blocks.append(conv(cin, cout, 1))
            else:
                blocks.extend([conv(cin, cout), conv(cout, cout)])
        self.body = nn.Sequential(*blocks)
        self.attention = MCPAM(cin, cout)

    def forward(self, y):
        return self.attention(self.body(y), y)


class TBMSM(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.scale = (3 * channels) ** -0.5  # d as defined below equation 13
        self.branches = nn.ModuleList(
            nn.Conv2d(channels, 3 * channels, k, padding=k//2) for k in (3, 5, 7))
        self.fuse = nn.Conv2d(3 * channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        outputs = []
        for branch in self.branches:
            qkv = branch(x).reshape(b, 3, self.heads, c//self.heads, h*w)
            q, k, v = qkv.transpose(-1, -2).contiguous().unbind(1)
            z = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
            outputs.append(z.transpose(-1, -2).reshape(b, c, h, w))
        return self.fuse(torch.cat(outputs, 1))


class MATUNet(nn.Module):
    def __init__(self, classes=4):
        super().__init__()
        widths = [16, 32, 64, 128, 256]
        self.encoder = nn.ModuleList(Stage(i, o) for i, o in zip([1]+widths, widths))
        self.bottom = TBMSM(256)
        self.gate = MCPAM(256, 256)
        self.up = nn.ModuleList(nn.ConvTranspose2d(2*c, c, 2, 2) for c in widths[-2::-1])
        self.decoder = nn.ModuleList(Stage(2*c, c, True) for c in widths[-2::-1])
        self.head = nn.Conv2d(16, classes, 1)

    def forward(self, x):
        if x.shape[-1] % 16 or x.shape[-2] % 16:
            raise ValueError("Input dimensions must be multiples of 16")
        skips = []
        for stage in self.encoder[:-1]:
            x = stage(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.encoder[-1](x)
        x = self.gate(self.bottom(x), x)
        for up, stage, skip in zip(self.up, self.decoder, reversed(skips)):
            x = stage(torch.cat([up(x), skip], 1))
        return self.head(x)


def objective(logits, a, b):
    """CE and foreground soft Dice, averaged labels for paired readers."""
    z = logits.float()
    ce = (F.cross_entropy(z, a) + F.cross_entropy(z, b)) / 2
    p = z.softmax(1)[:, 1:]
    y = torch.stack([((a == c).float() + (b == c).float()) / 2
                     for c in range(1, z.size(1))], 1)
    dims = (0, 2, 3)
    dice = (2*(p*y).sum(dims)+1e-6) / (p.sum(dims)+y.sum(dims)+1e-6)
    return (ce + 1 - dice.mean()) / 2
