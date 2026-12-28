"""Training objective of the diffusion stages (Section 3.5.4).

    L = E_t [ w(t) * mean_n( omega_k(n) * (v_hat_n - v_t,n)^2 ) ]
    w(t) = min(SNR(t), gamma) / (SNR(t) + 1)                (Min-SNR, gamma = 5)

omega gives weight 1 to the luma channels and 0.5 to the chroma channels, and is
normalized to mean 1 over the channels of each stage. During training the whole
condition of a sample is set to zero with probability ``cond_drop``, so that the
network also learns the unconditional prediction used by classifier-free guidance.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..data.dct import AC_CHANNELS, N_AC
from .schedule import CosineSchedule


def minsnr_weight(schedule: CosineSchedule, t: torch.Tensor, gamma: float = 5.0) -> torch.Tensor:
    snr = schedule.snr(t)
    return snr.clamp(max=gamma) / (snr + 1)


def channel_weights(indices: torch.Tensor, luma: float = 1.0, chroma: float = 0.5) -> torch.Tensor:
    """Loss weights [1, C, 1, 1] for the given AC channels, normalized to mean 1."""
    w = torch.full((AC_CHANNELS,), chroma)
    w[:N_AC] = luma
    w = w[indices]
    return (w / w.mean()).view(1, -1, 1, 1)


def drop_condition(extra: torch.Tensor, p: float) -> torch.Tensor:
    """Set the whole condition of each sample to zero with probability p."""
    if p <= 0:
        return extra
    keep = (torch.rand(extra.shape[0], device=extra.device) >= p).to(extra.dtype)
    return extra * keep[:, None, None, None]


def diffusion_loss(net: nn.Module, schedule: CosineSchedule, x0: torch.Tensor, extra: torch.Tensor,
                   weights: torch.Tensor, gamma: float = 5.0, autocast_dtype: torch.dtype | None = None):
    """Min-SNR weighted v-prediction loss for one batch.

    x0:     clean (normalized) residual of the stage            [B, C, H, W]
    extra:  condition concatenated to the noisy input           [B, C_extra, H, W]
    Returns the loss and the unweighted per-sample v-MSE.
    """
    t = torch.randint(0, schedule.T, (x0.shape[0],), device=x0.device)
    xt, noise = schedule.add_noise(x0, t)
    with torch.autocast(x0.device.type, dtype=autocast_dtype or torch.bfloat16, enabled=autocast_dtype is not None):
        v_pred = net(torch.cat([xt, extra], 1), t)
    per_sample = (weights.to(x0.device) * (v_pred.float() - schedule.v_target(x0, noise, t)) ** 2).mean(dim=(1, 2, 3))
    return (minsnr_weight(schedule, t, gamma) * per_sample).mean(), per_sample.detach()
