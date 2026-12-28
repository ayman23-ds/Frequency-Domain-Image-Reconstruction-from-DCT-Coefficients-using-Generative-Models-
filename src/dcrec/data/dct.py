"""Block DCT utilities (Sections 3.2 and 4.1.1 of the thesis).

Coefficient layout
------------------
Every color component (Y, Cb, Cr) is split into 8x8 blocks. Inside a block, the
coefficient at vertical frequency u and horizontal frequency v has position
r = 8u + v, so r = 0 is the DC coefficient and r = 1..63 are the AC coefficients.

For an image with an H x W block grid:
    D : [3, H, W]           DC map, one channel per component (Y, Cb, Cr)
    A : [189, H, W]         AC tensor, 63 channels per component, ordered Y, Cb, Cr
    full : [192, H, W]      all coefficients, channel 64 * c + r for component c

At 256x256 the block grid is 32x32; at 128x128 it is 16x16.
"""

from __future__ import annotations

import math
import os
import tempfile

import jpegio
import numpy as np
import torch
from PIL import Image

BLOCK = 8
N_COMPONENTS = 3
N_AC = BLOCK * BLOCK - 1            # 63 AC positions per component
AC_CHANNELS = N_COMPONENTS * N_AC   # 189
FULL_CHANNELS = N_COMPONENTS * BLOCK * BLOCK  # 192


# ---------------------------------------------------------------------------
# Extraction from images (JPEG at quality 100, 4:4:4)
# ---------------------------------------------------------------------------
def _component_to_channels(coef: np.ndarray) -> np.ndarray:
    """[8H, 8W] block-wise coefficients -> [64, H, W], channel r = 8u + v."""
    h, w = coef.shape[0] // BLOCK, coef.shape[1] // BLOCK
    blocks = coef.reshape(h, BLOCK, w, BLOCK)          # [H, u, W, v]
    return blocks.transpose(1, 3, 0, 2).reshape(BLOCK * BLOCK, h, w)


def extract_dct(image: Image.Image | str, resolution: int, quality: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Return the DC map D [3, H, W] and AC tensor A [189, H, W] of an image.

    The image is resized to ``resolution`` with bicubic interpolation, encoded as
    a JPEG file at the given quality with 4:4:4 chroma sampling (Pillow), and the
    quantized DCT coefficients are read from the file with jpegio. At quality 100
    every quantization step equals one, so these are the DCT coefficients of the
    level-shifted YCbCr image.
    """
    if resolution % BLOCK != 0:
        raise ValueError("resolution must be divisible by 8")
    if isinstance(image, str):
        image = Image.open(image)
    image = image.convert("RGB")
    if image.size != (resolution, resolution):
        image = image.resize((resolution, resolution), Image.BICUBIC)

    fd, path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        image.save(path, format="JPEG", quality=quality, subsampling=0)
        jpeg = jpegio.read(path)
        comps = [_component_to_channels(np.asarray(jpeg.coef_arrays[c])) for c in range(N_COMPONENTS)]
    finally:
        os.remove(path)

    dc = np.stack([c[0] for c in comps]).astype(np.int16)                 # [3, H, W]
    ac = np.concatenate([c[1:] for c in comps]).astype(np.int16)          # [189, H, W]
    return dc, ac


# ---------------------------------------------------------------------------
# Channel layout helpers (work on [B, C, H, W] tensors, scaled or not)
# ---------------------------------------------------------------------------
def combine_dc_ac(dc: torch.Tensor, ac: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] + [B, 189, H, W] -> [B, 192, H, W] (channel 64c + r)."""
    if dc.shape[1] != N_COMPONENTS or ac.shape[1] != AC_CHANNELS:
        raise ValueError(f"expected 3 DC and 189 AC channels, got {dc.shape[1]} and {ac.shape[1]}")
    parts = []
    for c in range(N_COMPONENTS):
        parts.append(dc[:, c:c + 1])
        parts.append(ac[:, N_AC * c:N_AC * (c + 1)])
    return torch.cat(parts, dim=1)


def split_dc_ac(full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, 192, H, W] -> DC [B, 3, H, W] and AC [B, 189, H, W]."""
    s = BLOCK * BLOCK
    dc = torch.cat([full[:, s * c:s * c + 1] for c in range(N_COMPONENTS)], dim=1)
    ac = torch.cat([full[:, s * c + 1:s * (c + 1)] for c in range(N_COMPONENTS)], dim=1)
    return dc, ac


def dc_only_full(dc: torch.Tensor) -> torch.Tensor:
    """DC map with all AC coefficients set to zero, as a [B, 192, H, W] tensor."""
    b, _, h, w = dc.shape
    return combine_dc_ac(dc, dc.new_zeros(b, AC_CHANNELS, h, w))


# ---------------------------------------------------------------------------
# Frequency bands (Section 3.5.2): level l = u + v of each AC position
# ---------------------------------------------------------------------------
def band_indices(low_max: int = 2, mid_max: int = 6) -> dict[str, torch.Tensor]:
    """Indices into the 189 AC channels for the low, mid and high bands.

    low: l <= low_max (5 positions), mid: low_max < l <= mid_max (22 positions),
    high: l > mid_max (36 positions). Also returns "low_mid", the Stage 1 channels.
    """
    r = torch.arange(1, BLOCK * BLOCK)
    level = r // BLOCK + r % BLOCK
    masks = {
        "low": level <= low_max,
        "mid": (level > low_max) & (level <= mid_max),
        "high": level > mid_max,
        "low_mid": level <= mid_max,
    }
    out = {}
    for name, m in masks.items():
        pos = torch.nonzero(m).flatten()
        out[name] = torch.cat([pos + N_AC * c for c in range(N_COMPONENTS)])
    return out


# ---------------------------------------------------------------------------
# Differentiable block DCT / IDCT and color conversion (Section 3.2.4)
# ---------------------------------------------------------------------------
def dct_matrix(n: int = BLOCK, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal DCT-II matrix T, so that F = T X T^T and X = T^T F T."""
    k = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
    x = torch.arange(n, device=device, dtype=dtype).unsqueeze(0)
    t = torch.cos(math.pi * (2 * x + 1) * k / (2 * n))
    t[0, :] *= 1 / math.sqrt(2)
    return t * math.sqrt(2 / n)


def block_idct_component(coef: torch.Tensor) -> torch.Tensor:
    """[B, 64, H, W] coefficients of one component -> [B, 1, 8H, 8W] pixels (level shift removed)."""
    b, c, h, w = coef.shape
    if c != BLOCK * BLOCK:
        raise ValueError(f"expected 64 channels, got {c}")
    blocks = coef.reshape(b, BLOCK, BLOCK, h, w).permute(0, 3, 4, 1, 2)   # [B, H, W, u, v]
    t = dct_matrix(BLOCK, coef.device, coef.dtype)
    pix = t.transpose(0, 1) @ blocks @ t                                   # [B, H, W, y, x]
    pix = pix.permute(0, 1, 3, 2, 4).reshape(b, 1, h * BLOCK, w * BLOCK)
    return pix + 128.0


def block_dct_component(pix: torch.Tensor) -> torch.Tensor:
    """[B, 1, 8H, 8W] pixels in [0, 255] -> [B, 64, H, W] coefficients (with level shift)."""
    b, _, hh, ww = pix.shape
    h, w = hh // BLOCK, ww // BLOCK
    blocks = (pix - 128.0).reshape(b, h, BLOCK, w, BLOCK).permute(0, 1, 3, 2, 4)  # [B, H, W, y, x]
    t = dct_matrix(BLOCK, pix.device, pix.dtype)
    coef = t @ blocks @ t.transpose(0, 1)                                         # [B, H, W, u, v]
    return coef.permute(0, 3, 4, 1, 2).reshape(b, BLOCK * BLOCK, h, w)


def rgb_to_ycbcr(rgb: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] RGB in [0, 255] -> YCbCr (JPEG / ITU-R BT.601 full range)."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return torch.cat([y, cb, cr], dim=1)


def ycbcr_to_rgb(ycc: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] YCbCr -> RGB in [0, 255] (not clamped)."""
    y, cb, cr = ycc[:, 0:1], ycc[:, 1:2] - 128.0, ycc[:, 2:3] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.cat([r, g, b], dim=1)


def idct_rgb(full: torch.Tensor, clamp: bool = True) -> torch.Tensor:
    """Unscaled coefficients [B, 192, H, W] (or a DC map [B, 3, H, W]) -> RGB in [0, 255].

    With clamp=True, Y, Cb and Cr are clamped to [0, 255] before the color
    conversion and RGB is clamped after it, as a JPEG decoder does.
    """
    if full.shape[1] == N_COMPONENTS:
        full = dc_only_full(full)
    if full.shape[1] != FULL_CHANNELS:
        raise ValueError(f"expected 3 or 192 channels, got {full.shape[1]}")
    s = BLOCK * BLOCK
    ycc = torch.cat([block_idct_component(full[:, s * c:s * (c + 1)]) for c in range(N_COMPONENTS)], dim=1)
    if clamp:
        ycc = ycc.clamp(0.0, 255.0)
    rgb = ycbcr_to_rgb(ycc)
    return rgb.clamp(0.0, 255.0) if clamp else rgb


def dct_rgb(rgb: torch.Tensor) -> torch.Tensor:
    """RGB in [0, 255] [B, 3, 8H, 8W] -> unscaled coefficients [B, 192, H, W]."""
    ycc = rgb_to_ycbcr(rgb)
    return torch.cat([block_dct_component(ycc[:, c:c + 1]) for c in range(N_COMPONENTS)], dim=1)
