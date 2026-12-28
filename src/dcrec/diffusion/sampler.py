"""Deterministic DDIM sampling with classifier-free guidance (Section 3.5.5).

At each of the S timesteps (evenly spaced from T - 1 to 0):

    v_hat   = v_uncond + g (v_cond - v_uncond)            (g = 1: conditional only)
    x0_hat  = sqrt(a_t) x_t - sqrt(1 - a_t) v_hat,  clipped to [-kappa, kappa]
    eps_hat = sqrt(1 - a_t) x_t + sqrt(a_t) v_hat
    x_next  = sqrt(a_next) x0_hat + sqrt(1 - a_next) eps_hat

The unconditional prediction uses a condition of zeros, as in training.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .schedule import CosineSchedule


@torch.no_grad()
def ddim_sample(net: nn.Module, schedule: CosineSchedule, extra: torch.Tensor, out_ch: int,
                steps: int = 50, guidance: float = 1.0, clip_x0: float = 6.0,
                generator: torch.Generator | None = None,
                autocast_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Sample one stage. ``extra`` is the condition [B, C_extra, H, W]; returns [B, out_ch, H, W]."""
    net.eval()
    b, _, h, w = extra.shape
    dev = extra.device
    x = torch.randn(b, out_ch, h, w, device=dev, generator=generator)
    ts = torch.linspace(schedule.T - 1, 0, steps, device=dev).long()
    null = torch.zeros_like(extra)
    use_amp = autocast_dtype is not None

    for i, t in enumerate(ts):
        a = schedule.alphas_bar[t]
        tt = t.repeat(b)
        with torch.autocast(dev.type, dtype=autocast_dtype or torch.bfloat16, enabled=use_amp):
            v_c = net(torch.cat([x, extra], 1), tt).float()
            if guidance != 1.0:
                v_u = net(torch.cat([x, null], 1), tt).float()
        v = v_c if guidance == 1.0 else v_u + guidance * (v_c - v_u)
        x0 = (a.sqrt() * x - (1 - a).sqrt() * v).clamp(-clip_x0, clip_x0)
        eps = (1 - a).sqrt() * x + a.sqrt() * v
        if i + 1 < steps:
            a_next = schedule.alphas_bar[ts[i + 1]]
            x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
        else:
            x = x0
    return x


@torch.no_grad()
def sample_two_stage(net1: nn.Module, net2: nn.Module, schedule: CosineSchedule, cond: torch.Tensor,
                     idx_low_mid: torch.Tensor, idx_high: torch.Tensor, steps: int = 50,
                     g1: float = 2.0, g2: float = 1.0, clip_x0: float = 6.0, seed: int | None = 0,
                     autocast_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Stage 1 (low + mid), then Stage 2 (high) conditioned on Stage 1.

    Returns the normalized residual of all 189 AC channels [B, 189, H, W].
    """
    gen = None
    if seed is not None:
        gen = torch.Generator(device=cond.device).manual_seed(seed)
    n_lm, n_h = len(idx_low_mid), len(idx_high)
    lm = ddim_sample(net1, schedule, cond, n_lm, steps, g1, clip_x0, gen, autocast_dtype)
    hi = ddim_sample(net2, schedule, torch.cat([cond, lm], 1), n_h, steps, g2, clip_x0, gen, autocast_dtype)
    out = cond.new_zeros(cond.shape[0], n_lm + n_h, *cond.shape[2:])
    out[:, idx_low_mid.to(cond.device)] = lm
    out[:, idx_high.to(cond.device)] = hi
    return out
