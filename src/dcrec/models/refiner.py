"""CNN refiner in pixel space (Section 3.4).

A three-level U-Net (64 / 128 / 256 channels, 2 residual blocks per level) that
takes the coarse RGB image from the CVAE and two block-position channels, and
predicts a residual that is added to the input (global residual). The output
convolution is initialized to zero, so the refiner starts as the identity.

    input   [B, 3 + 2, H, W]   RGB in [0, 1] + position inside the 8x8 block
    output  [B, 3, H, W]       refined RGB (not clamped)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RefinerResBlock(nn.Module):
    """Two 3x3 convolutions with LeakyReLU (0.2) in between, plus the identity."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act(self.conv1(x)))


def _res_blocks(ch: int, n: int) -> nn.Sequential:
    return nn.Sequential(*[RefinerResBlock(ch) for _ in range(n)])


def block_position(b: int, h: int, w: int, block: int, device, dtype) -> torch.Tensor:
    """[B, 2, H, W]: vertical and horizontal position inside each block, from 0 to 1."""
    ys = (torch.arange(h, device=device, dtype=dtype) % block) / (block - 1)
    xs = (torch.arange(w, device=device, dtype=dtype) % block) / (block - 1)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy, xx], dim=0).unsqueeze(0).expand(b, -1, -1, -1)


class Refiner(nn.Module):
    def __init__(self, ch: int = 64, n_blocks: int = 2, block: int = 8):
        super().__init__()
        self.block = block
        c1, c2, c3 = ch, ch * 2, ch * 4
        self.act = nn.LeakyReLU(0.2, inplace=True)

        # Encoder
        self.head = nn.Conv2d(5, c1, 3, padding=1)
        self.enc1 = _res_blocks(c1, n_blocks)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.enc2 = _res_blocks(c2, n_blocks)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)

        # Bottleneck
        self.mid = _res_blocks(c3, n_blocks)

        # Decoder (nearest upsampling + 3x3 conv, skip fused with a 1x1 conv)
        self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
        self.fuse2 = nn.Conv2d(c2 * 2, c2, 1)
        self.dec2 = _res_blocks(c2, n_blocks)
        self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.fuse1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = _res_blocks(c1, n_blocks)

        self.tail = nn.Conv2d(c1, 3, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, rgb01: torch.Tensor) -> torch.Tensor:
        b, _, h, w = rgb01.shape
        pos = block_position(b, h, w, self.block, rgb01.device, rgb01.dtype)

        x = self.head(torch.cat([rgb01, pos], dim=1))
        s1 = self.enc1(x)
        s2 = self.enc2(self.act(self.down1(s1)))
        m = self.mid(self.act(self.down2(s2)))

        d2 = self.act(self.up2(F.interpolate(m, scale_factor=2, mode="nearest")))
        d2 = self.dec2(self.fuse2(torch.cat([d2, s2], dim=1)))
        d1 = self.act(self.up1(F.interpolate(d2, scale_factor=2, mode="nearest")))
        d1 = self.dec1(self.fuse1(torch.cat([d1, s1], dim=1)))

        return rgb01 + self.tail(d1)


def build_refiner(cfg: dict) -> Refiner:
    r = cfg["refiner"]
    return Refiner(ch=r["channels"][0], n_blocks=r["res_blocks_per_level"], block=cfg["data"]["block_size"])
