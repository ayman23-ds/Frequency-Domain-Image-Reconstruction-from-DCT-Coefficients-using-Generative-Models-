"""Cosine noise schedule and v-parameterization (Section 3.5.4).

    beta_t     = min(1 - f(t+1) / f(t), 0.999),  f(t) = cos^2(((t / T) + s) / (1 + s) * pi / 2)
    alpha_bar  = prod_{i <= t} (1 - beta_i)

    x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps
    v_t = sqrt(alpha_bar_t) eps - sqrt(1 - alpha_bar_t) x_0
"""

from __future__ import annotations

import math

import torch


def cosine_alphas_bar(timesteps: int = 1000, s: float = 0.008) -> torch.Tensor:
    steps = torch.linspace(0, timesteps, timesteps + 1)
    f = torch.cos((steps / timesteps + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0)


class CosineSchedule:
    def __init__(self, timesteps: int = 1000, device=None):
        self.T = timesteps
        self.alphas_bar = cosine_alphas_bar(timesteps).to(device)

    def to(self, device) -> "CosineSchedule":
        self.alphas_bar = self.alphas_bar.to(device)
        return self

    def _ab(self, t: torch.Tensor) -> torch.Tensor:
        return self.alphas_bar[t][:, None, None, None]

    def add_noise(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        """Sample x_t from x_0. Returns x_t and the noise."""
        if noise is None:
            noise = torch.randn_like(x0)
        a = self._ab(t)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise, noise

    def v_target(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        a = self._ab(t)
        return a.sqrt() * noise - (1 - a).sqrt() * x0

    def snr(self, t: torch.Tensor) -> torch.Tensor:
        a = self.alphas_bar[t]
        return a / (1 - a)
