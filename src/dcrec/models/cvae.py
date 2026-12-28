"""Conditional-prior CVAE for AC reconstruction (Section 3.3).

Shapes at 256x256 (n_down = 2); at 128x128 (n_down = 1) the DC grid is 16x16
and the latent keeps the same 8x8 size.

    D_s  [B, 3, 32, 32]   --Ec-->  h_c [B, 256, 8, 8]
    A_s  [B, 189, 32, 32] --Ea-->  h_a [B, 256, 8, 8]          (training only)

    posterior q(z | A, D):  [h_a ; h_c] (512 ch) -> 1x1 convs -> mu_q, logvar_q  [B, 64, 8, 8]
    prior     p(z | D):      h_c                  -> 1x1 convs -> mu_p, logvar_p  [B, 64, 8, 8]

    decoder: [z ; R(h_c)] (64 + 16 ch) -> ResBlock -> n_down x ResBlockUp
             -> ResBlock -> 3x3 conv -> A_s_hat [B, 189, 32, 32]

R is a 1x1 convolution that compresses the condition to 16 channels; during
training the compressed condition is dropped for a whole sample with
probability ``cond_drop_prob``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..data.dct import AC_CHANNELS, N_COMPONENTS
from .blocks import ResBlock, ResBlockDown, ResBlockUp


def _encoder(in_ch: int, base: int, n_down: int) -> nn.Sequential:
    """n_down residual downsampling blocks, then one residual block -> 2*base channels."""
    layers: list[nn.Module] = [ResBlockDown(in_ch, base)]
    ch = base
    for _ in range(n_down - 1):
        layers.append(ResBlockDown(ch, base * 2))
        ch = base * 2
    layers.append(ResBlock(ch, base * 2))
    return nn.Sequential(*layers)


class ConditionalPriorCVAE(nn.Module):
    def __init__(self, latent_channels: int = 64, cond_channels: int = 16, base: int = 128,
                 cond_drop_prob: float = 0.15, n_down: int = 2):
        super().__init__()
        self.latent_channels = latent_channels
        self.cond_channels = cond_channels
        self.cond_drop_prob = cond_drop_prob
        self.n_down = n_down
        feat = base * 2

        # Condition encoder Ec (DC map) and target encoder Ea (AC tensor)
        self.cond_net = _encoder(N_COMPONENTS, base, n_down)
        self.encoder_conv = _encoder(AC_CHANNELS, base, n_down)

        # Condition compression R for the decoder
        self.cond_dec_reduce = nn.Conv2d(feat, cond_channels, 1, bias=False)

        # Posterior network f_phi and conditional prior network f_psi
        self.posterior_mu = nn.Conv2d(2 * feat, latent_channels, 1)
        self.posterior_logvar = nn.Conv2d(2 * feat, latent_channels, 1)
        self.prior_mu = nn.Conv2d(feat, latent_channels, 1)
        self.prior_logvar = nn.Conv2d(feat, latent_channels, 1)

        # Decoder G_theta
        layers: list[nn.Module] = [ResBlock(latent_channels + cond_channels, feat)]
        ch = feat
        for _ in range(n_down):
            layers.append(ResBlockUp(ch, base))
            ch = base
        layers.append(ResBlock(base, base))
        layers.append(nn.Conv2d(base, AC_CHANNELS, 3, padding=1))
        self.decoder = nn.Sequential(*layers)

    # ------------------------------------------------------------------
    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def encode(self, dc: torch.Tensor, ac: torch.Tensor):
        """Posterior q(z | A, D). Returns mu_q, logvar_q and the condition features h_c."""
        h_c = self.cond_net(dc)
        h_a = self.encoder_conv(ac)
        h = torch.cat([h_a, h_c], dim=1)
        return self.posterior_mu(h), self.posterior_logvar(h), h_c

    def prior_from_features(self, h_c: torch.Tensor):
        return self.prior_mu(h_c), self.prior_logvar(h_c)

    def prior(self, dc: torch.Tensor):
        """Conditional prior p(z | D). Returns mu_p, logvar_p and h_c."""
        h_c = self.cond_net(dc)
        mu_p, logvar_p = self.prior_from_features(h_c)
        return mu_p, logvar_p, h_c

    def decode(self, z: torch.Tensor, h_c: torch.Tensor) -> torch.Tensor:
        c = self.cond_dec_reduce(h_c)
        if self.training and self.cond_drop_prob > 0.0:
            keep = (torch.rand(c.shape[0], 1, 1, 1, device=c.device) > self.cond_drop_prob).to(c.dtype)
            c = c * keep
        return self.decoder(torch.cat([z, c], dim=1))

    # ------------------------------------------------------------------
    def forward(self, dc: torch.Tensor, ac: torch.Tensor):
        """Training pass with z sampled from the posterior.

        Returns the predicted scaled AC tensor and mu_q, logvar_q, mu_p, logvar_p.
        """
        mu_q, logvar_q, h_c = self.encode(dc, ac)
        mu_p, logvar_p = self.prior_from_features(h_c)
        z = self.reparameterize(mu_q, logvar_q)
        return self.decode(z, h_c), mu_q, logvar_q, mu_p, logvar_p

    def generate_mean(self, dc: torch.Tensor) -> torch.Tensor:
        """Deterministic inference with z = mu_p (Section 3.3.5)."""
        mu_p, _, h_c = self.prior(dc)
        return self.decode(mu_p, h_c)

    def generate(self, dc: torch.Tensor) -> torch.Tensor:
        """Stochastic inference with z sampled from the prior."""
        mu_p, logvar_p, h_c = self.prior(dc)
        return self.decode(self.reparameterize(mu_p, logvar_p), h_c)


def build_cvae(cfg: dict) -> ConditionalPriorCVAE:
    """Build the CVAE from a config dict (see configs/*.yaml)."""
    c = cfg["cvae"]
    return ConditionalPriorCVAE(
        latent_channels=c["latent_channels"],
        cond_channels=c["cond_compressed_channels"],
        base=c["feature_channels"] // 2,
        cond_drop_prob=c["cond_dropout"],
        n_down=c["encoder_downsample"],
    )
