"""Complete reconstruction pipeline (Algorithm 1, Section 3.6.4).

    Phase I
      1. A_s_hat = CVAE(D_s) with z = mu_p
      2. coarse  = IDCT(D, s^-1(A_s_hat))                 RGB in [0, 1]
      3. x_ref   = clamp(Refiner(coarse), 0, 1)
      4. A_ref   = AC part of DCT(x_ref)
    Phase II
      5. c_d     = N_c([D_s ; s(A_ref)])
      6. R_bar   = Stage 1 (low + mid), then Stage 2 (high)   (DDIM + CFG)
      7. R       = denormalize(R_bar)
      8. A_hat   = A_ref + W * R                              (band weights)
      9. x_hat   = IDCT(D, A_hat)                             observed DC re-imposed

D_s is the scaled DC map, as returned by the dataset.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .data.dct import band_indices, combine_dc_ac, dct_rgb, idct_rgb, split_dc_ac
from .data.transforms import ChannelStats, signed_exp, signed_log
from .diffusion.sampler import sample_two_stage
from .diffusion.schedule import CosineSchedule
from .models.cvae import build_cvae
from .models.refiner import build_refiner
from .models.unet import build_stage_unet


def band_weight_vector(w_low: float, w_mid: float, w_high: float, low_max: int = 2, mid_max: int = 6) -> torch.Tensor:
    """Weights [1, 189, 1, 1] that scale the residual of each frequency band."""
    w = torch.empty(189)
    idx = band_indices(low_max, mid_max)
    w[idx["low"]], w[idx["mid"]], w[idx["high"]] = w_low, w_mid, w_high
    return w.view(1, -1, 1, 1)


def load_weights(model: nn.Module, path: str, keys=("ema", "model_state_dict", "refiner_state_dict", "state_dict")) -> nn.Module:
    """Load a checkpoint that stores the weights under one of ``keys`` (or directly)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = next((ck[k] for k in keys if isinstance(ck, dict) and k in ck), ck)
    model.load_state_dict(state)
    return model


class Reconstructor(nn.Module):
    def __init__(self, cvae: nn.Module, refiner: nn.Module, stage1: nn.Module | None = None,
                 stage2: nn.Module | None = None, res_stats: ChannelStats | None = None,
                 cond_stats: ChannelStats | None = None, timesteps: int = 1000,
                 low_max: int = 2, mid_max: int = 6):
        super().__init__()
        self.cvae, self.refiner, self.stage1, self.stage2 = cvae, refiner, stage1, stage2
        self.res_stats, self.cond_stats = res_stats, cond_stats
        self.schedule = CosineSchedule(timesteps)
        self.low_max, self.mid_max = low_max, mid_max
        bands = band_indices(low_max, mid_max)
        self.idx_low_mid, self.idx_high = bands["low_mid"], bands["high"]

    # ------------------------------------------------------------------ Phase I
    @staticmethod
    @torch.no_grad()
    def target(dc_s: torch.Tensor, ac_s: torch.Tensor) -> torch.Tensor:
        """Ground-truth image x_bar, the inverse DCT of the true coefficients, in [0, 1]."""
        rgb = idct_rgb(signed_exp(combine_dc_ac(dc_s, ac_s), None), clamp=False) / 255.0
        return rgb.clamp(0, 1)

    @staticmethod
    @torch.no_grad()
    def dc_only(dc_s: torch.Tensor) -> torch.Tensor:
        """DC-only image (all AC coefficients set to zero), in [0, 1]."""
        return idct_rgb(signed_exp(dc_s, None), clamp=True) / 255.0

    @torch.no_grad()
    def coarse(self, dc_s: torch.Tensor) -> torch.Tensor:
        """CVAE reconstruction with z = mu_p, as RGB in [0, 1]."""
        self.cvae.eval()
        ac_s = self.cvae.generate_mean(dc_s)
        rgb = idct_rgb(signed_exp(combine_dc_ac(dc_s, ac_s), 8.0), clamp=False) / 255.0
        return rgb.clamp(0, 1)

    @torch.no_grad()
    def phase1(self, dc_s: torch.Tensor, chunk: int = 32):
        """Returns the reference image x_ref in [0, 1] and its AC coefficients A_ref (unscaled)."""
        self.refiner.eval()
        coarse = self.coarse(dc_s)
        refined = torch.cat([self.refiner(coarse[i:i + chunk]).clamp(0, 1) for i in range(0, coarse.shape[0], chunk)])
        _, ac_ref = split_dc_ac(dct_rgb(refined * 255.0))
        return refined, ac_ref

    # ------------------------------------------------------------------ Phase II
    def condition(self, dc_s: torch.Tensor, ac_ref: torch.Tensor) -> torch.Tensor:
        """Normalized condition c_d [B, 192, H, W]."""
        return self.cond_stats.normalize(torch.cat([dc_s, signed_log(ac_ref)], dim=1))

    @torch.no_grad()
    def prepare_batch(self, dc_s: torch.Tensor, ac_s: torch.Tensor):
        """Diffusion training inputs: normalized residual x0, condition, A_ref and x_ref."""
        refined, ac_ref = self.phase1(dc_s)
        x0 = self.res_stats.normalize(signed_exp(ac_s, None) - ac_ref)
        return x0, self.condition(dc_s, ac_ref), ac_ref, refined

    def assemble(self, dc_s: torch.Tensor, ac_ref: torch.Tensor, res_norm: torch.Tensor,
                 weights: torch.Tensor) -> torch.Tensor:
        """A_hat = A_ref + W * R, with the observed DC; returns RGB in [0, 1]."""
        res = self.res_stats.denormalize(res_norm)
        ac = ac_ref + weights.to(res.device, res.dtype) * res
        full = combine_dc_ac(signed_exp(dc_s, None), ac)
        return idct_rgb(full, clamp=True) / 255.0

    @torch.no_grad()
    def forward(self, dc_s: torch.Tensor, band_weights=(0.5, 0.5, 0.5), g1: float = 2.0, g2: float = 1.0,
                steps: int = 50, clip_x0: float = 6.0, seed: int | None = 0,
                autocast_dtype: torch.dtype | None = None) -> dict:
        """Full reconstruction. Returns the Phase I image and the final image, in [0, 1]."""
        refined, ac_ref = self.phase1(dc_s)
        out = {"phase1": refined}
        if self.stage1 is None or self.stage2 is None:
            return out
        self.schedule.to(dc_s.device)
        cond = self.condition(dc_s, ac_ref)
        res_norm = sample_two_stage(self.stage1, self.stage2, self.schedule, cond, self.idx_low_mid,
                                    self.idx_high, steps, g1, g2, clip_x0, seed, autocast_dtype)
        w = band_weight_vector(*band_weights, self.low_max, self.mid_max)
        out["final"] = self.assemble(dc_s, ac_ref, res_norm, w)
        return out


def build_reconstructor(cfg: dict, cvae_ckpt: str, refiner_ckpt: str, stage1_ckpt: str | None = None,
                        stage2_ckpt: str | None = None, res_stats: str | None = None,
                        cond_stats: str | None = None) -> Reconstructor:
    """Build the pipeline from a config and checkpoint files (Phase II is optional)."""
    d = cfg["diffusion"]
    cvae = load_weights(build_cvae(cfg), cvae_ckpt)
    refiner = load_weights(build_refiner(cfg), refiner_ckpt)
    s1 = load_weights(build_stage_unet(cfg, 1), stage1_ckpt) if stage1_ckpt else None
    s2 = load_weights(build_stage_unet(cfg, 2), stage2_ckpt) if stage2_ckpt else None
    rs = ChannelStats.load(res_stats, std_min=d["residual_sigma_min"]) if res_stats else None
    cs = ChannelStats.load(cond_stats, std_min=1e-3) if cond_stats else None
    return Reconstructor(cvae, refiner, s1, s2, rs, cs, d["timesteps"], d["bands"]["low_max"], d["bands"]["mid_max"])
