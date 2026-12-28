"""Denoising U-Net of the two diffusion stages (Section 3.5.3).

The network works directly on the block grid (32x32 at 256x256, 16x16 at
128x128). It has four resolution levels with two residual blocks each, using
C channels at the first level and 2C below. Self-attention is used in the
bottleneck and at the third level, and optionally at the second level
(``attn_level1``, used by Stage 1). The timestep is encoded with a sinusoidal
embedding and an MLP, and added in every residual block. The output
convolution is initialized to zero.

At 256x256 the levels are 32, 16, 8 and 4, so Stage 1 has attention at
16, 8 and 4, and Stage 2 at 8 and 4.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class DiffResBlock(nn.Module):
    """GroupNorm, SiLU, 3x3 conv; add the timestep; GroupNorm, SiLU, dropout, 3x3 conv; skip."""

    def __init__(self, cin: int, cout: int, tdim: int, dropout: float = 0.1):
        super().__init__()
        self.n1 = nn.GroupNorm(32, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(32, cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(temb))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class DiffAttn(nn.Module):
    """Multi-head self-attention over all positions, with a residual connection."""

    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.n = nn.GroupNorm(32, c)
        self.a = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.n(x).flatten(2).transpose(1, 2)
        y, _ = self.a(y, y, y, need_weights=False)
        return x + y.transpose(1, 2).reshape(b, c, h, w)


class DenoisingUNet(nn.Module):
    """Predicts the velocity v from [x_t ; condition] and the timestep t."""

    def __init__(self, in_ch: int, out_ch: int, c: int = 128, attn_level1: bool = False, dropout: float = 0.1):
        super().__init__()
        td = c * 4
        self.c = c

        def R(a: int, b: int) -> DiffResBlock:
            return DiffResBlock(a, b, td, dropout)

        self.temb = nn.Sequential(nn.Linear(c, td), nn.SiLU(), nn.Linear(td, td))
        self.inc = nn.Conv2d(in_ch, c, 3, padding=1)

        # Encoder
        self.e0 = nn.ModuleList([R(c, c), R(c, c)])
        self.down0 = nn.Conv2d(c, c, 3, 2, 1)
        self.e1 = nn.ModuleList([R(c, 2 * c), R(2 * c, 2 * c)])
        self.a1 = DiffAttn(2 * c) if attn_level1 else nn.Identity()
        self.down1 = nn.Conv2d(2 * c, 2 * c, 3, 2, 1)
        self.e2 = nn.ModuleList([R(2 * c, 2 * c), R(2 * c, 2 * c)])
        self.a2 = DiffAttn(2 * c)
        self.down2 = nn.Conv2d(2 * c, 2 * c, 3, 2, 1)
        self.e3 = nn.ModuleList([R(2 * c, 2 * c), R(2 * c, 2 * c)])

        # Bottleneck
        self.m1, self.ma, self.m2 = R(2 * c, 2 * c), DiffAttn(2 * c), R(2 * c, 2 * c)

        # Decoder
        self.d3 = nn.ModuleList([R(4 * c, 2 * c), R(2 * c, 2 * c)])
        self.up2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1)
        self.d2 = nn.ModuleList([R(4 * c, 2 * c), R(2 * c, 2 * c)])
        self.da2 = DiffAttn(2 * c)
        self.up1 = nn.Conv2d(2 * c, 2 * c, 3, padding=1)
        self.d1 = nn.ModuleList([R(4 * c, 2 * c), R(2 * c, 2 * c)])
        self.da1 = DiffAttn(2 * c) if attn_level1 else nn.Identity()
        self.up0 = nn.Conv2d(2 * c, 2 * c, 3, padding=1)
        self.d0 = nn.ModuleList([R(3 * c, c), R(c, c)])

        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.temb(timestep_embedding(t, self.c))

        def up(h: torch.Tensor) -> torch.Tensor:
            return F.interpolate(h, scale_factor=2, mode="nearest")

        h = self.inc(x)
        for blk in self.e0:
            h = blk(h, te)
        s0 = h
        h = self.down0(h)
        for blk in self.e1:
            h = blk(h, te)
        h = self.a1(h)
        s1 = h
        h = self.down1(h)
        for blk in self.e2:
            h = blk(h, te)
        h = self.a2(h)
        s2 = h
        h = self.down2(h)
        for blk in self.e3:
            h = blk(h, te)
        s3 = h

        h = self.m2(self.ma(self.m1(h, te)), te)

        h = torch.cat([h, s3], 1)
        for blk in self.d3:
            h = blk(h, te)
        h = torch.cat([self.up2(up(h)), s2], 1)
        for blk in self.d2:
            h = blk(h, te)
        h = self.da2(h)
        h = torch.cat([self.up1(up(h)), s1], 1)
        for blk in self.d1:
            h = blk(h, te)
        h = self.da1(h)
        h = torch.cat([self.up0(up(h)), s0], 1)
        for blk in self.d0:
            h = blk(h, te)
        return self.out(h)


def build_stage_unet(cfg: dict, stage: int) -> DenoisingUNet:
    """Stage 1 (low + mid) or Stage 2 (high), with the channel counts of Section 3.5.3.

    Stage 1 input:  noisy low+mid residual + condition (192)
    Stage 2 input:  noisy high residual + condition (192) + low+mid residual
    """
    d = cfg["diffusion"]
    s1, s2 = d["stage1"], d["stage2"]
    cond = 192
    grid = cfg["data"]["dc_grid"]
    st = s1 if stage == 1 else s2
    in_ch = st["out_channels"] + cond + (s1["out_channels"] if stage == 2 else 0)
    return DenoisingUNet(
        in_ch=in_ch,
        out_ch=st["out_channels"],
        c=st["base_channels"],
        attn_level1=(grid // 2) in st["attention_resolutions"],
    )
