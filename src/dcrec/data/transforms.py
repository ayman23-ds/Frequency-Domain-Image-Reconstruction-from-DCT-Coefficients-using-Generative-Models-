"""Value transforms of the DCT coefficients.

* Signed-logarithmic scaling (Section 3.2.3), used for the CVAE input and target
  and for the diffusion condition.
* Per-channel standardization (Section 3.5.1), used for the diffusion residual
  and condition. The statistics are computed once on the training set and kept fixed.
"""

from __future__ import annotations

from typing import Iterable

import torch


def signed_log(x: torch.Tensor) -> torch.Tensor:
    """s(a) = sign(a) * log(1 + |a|)."""
    return torch.sign(x) * torch.log1p(x.abs())


def signed_exp(x: torch.Tensor, clip: float | None = 8.0) -> torch.Tensor:
    """Inverse of signed_log: sign(a) * (exp(|a|) - 1).

    ``clip`` bounds the scaled values before the exponential, so that an
    unreliable network output cannot produce extreme coefficients. With the
    default of 8 the bound is about 2980, above the largest coefficient of an
    8-bit image, so valid coefficients are not changed.
    """
    if clip is not None:
        x = x.clamp(-clip, clip)
    return torch.sign(x) * torch.expm1(x.abs())


class ChannelStats:
    """Per-channel mean and standard deviation over the batch and spatial axes.

    normalize:   (x - mean) / max(std, std_min)
    denormalize: x * max(std, std_min) + mean
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, std_min: float = 0.0):
        self.mean = mean.flatten().float()
        self.std = std.flatten().float()
        self.std_min = float(std_min)

    def _shape(self, x: torch.Tensor):
        m = self.mean.to(x.device, x.dtype)[None, :, None, None]
        s = self.std.clamp_min(self.std_min).to(x.device, x.dtype)[None, :, None, None]
        return m, s

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        m, s = self._shape(x)
        return (x - m) / s

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        m, s = self._shape(x)
        return x * s + m

    @classmethod
    @torch.no_grad()
    def compute(cls, batches: Iterable[torch.Tensor], std_min: float = 0.0) -> "ChannelStats":
        """Accumulate mean and std over every value of every batch ([B, C, H, W])."""
        s1 = s2 = None
        count = 0
        for x in batches:
            x = x.double()
            if s1 is None:
                s1 = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
                s2 = torch.zeros_like(s1)
            s1 += x.sum(dim=(0, 2, 3))
            s2 += (x ** 2).sum(dim=(0, 2, 3))
            count += x.shape[0] * x.shape[2] * x.shape[3]
        if count == 0:
            raise ValueError("no batches to compute the statistics from")
        mean = s1 / count
        std = (s2 / count - mean ** 2).clamp_min(0).sqrt()
        return cls(mean.cpu(), std.cpu(), std_min)

    def state_dict(self) -> dict:
        return {"mean": self.mean.cpu(), "std": self.std.cpu(), "std_min": self.std_min}

    @classmethod
    def from_state_dict(cls, state: dict, std_min: float | None = None) -> "ChannelStats":
        """Also reads the files of the original experiments (keys ``res_mean`` / ``res_std``)."""
        mean = state["mean"] if "mean" in state else state["res_mean"]
        std = state["std"] if "std" in state else state["res_std"]
        if std_min is None:
            std_min = state.get("std_min", 0.0)
        return cls(mean, std, std_min)

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str, std_min: float | None = None) -> "ChannelStats":
        return cls.from_state_dict(torch.load(path, map_location="cpu"), std_min)
