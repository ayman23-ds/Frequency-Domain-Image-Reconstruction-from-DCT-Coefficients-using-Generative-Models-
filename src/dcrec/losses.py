"""Training losses of the CVAE and the refiner (Sections 3.3.4 and 3.4.3).

CVAE
    L_rec  = L_AC + 0.1 L_sp + 0.2 L_VGG + 0.1 L_SSIM
    L_post = L_rec(z ~ q) + beta * sum_k max(KL_k, lambda_free)
    L_pm   = L_rec(z = mu_p)
    L_CVAE = L_post + 0.3 L_pm

    L_AC is the L1 loss on the scaled AC coefficients. The pixel losses are
    computed on the RGB image obtained with the inverse scaling and the inverse
    DCT, which are differentiable.

Refiner
    L_R = L_pix + 0.1 L_VGG + 0.1 L_SSIM + 1.0 L_grad
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim
from torchvision.models import VGG19_Weights, vgg19

from .data.dct import combine_dc_ac, idct_rgb
from .data.transforms import signed_exp


# ---------------------------------------------------------------------------
# Image-space losses
# ---------------------------------------------------------------------------
class VGGPerceptualLoss(nn.Module):
    """L1 distance between VGG-19 features up to relu3_3 (ImageNet weights, frozen).

    Inputs are RGB images in [0, 1].
    """

    def __init__(self):
        super().__init__()
        self.vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in self.vgg.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        f_pred = self.vgg((pred - self.mean) / self.std)
        with torch.no_grad():
            f_target = self.vgg((target - self.mean) / self.std)
        return F.l1_loss(f_pred, f_target)


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - SSIM, for images in [0, 1]."""
    return 1.0 - ssim(pred, target, data_range=1.0, size_average=True)


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 between horizontal and vertical differences of all neighboring pixels,
    including the pairs across block boundaries."""
    dx = F.l1_loss(pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1])
    dy = F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
    return dx + dy


def coefficients_to_rgb01(dc_s: torch.Tensor, ac_s: torch.Tensor, clip: float | None = 8.0) -> torch.Tensor:
    """Scaled DC and AC -> RGB in [0, 1] (not clamped), through the inverse DCT."""
    full = signed_exp(combine_dc_ac(dc_s.float(), ac_s.float()), clip)
    return idct_rgb(full, clamp=False) / 255.0


# ---------------------------------------------------------------------------
# CVAE
# ---------------------------------------------------------------------------
def kl_free_bits(mu_q, logvar_q, mu_p, logvar_p, free_bits: float = 0.05):
    """KL(q || p) between diagonal Gaussians with free bits per latent element.

    Returns the free-bits KL (summed over latent elements, averaged over the
    batch), the raw KL, and the fraction of active elements (KL > free_bits).
    """
    mu_q, logvar_q, mu_p, logvar_p = (x.float() for x in (mu_q, logvar_q, mu_p, logvar_p))
    logvar_q = logvar_q.clamp(-10.0, 10.0)
    logvar_p = logvar_p.clamp(-10.0, 10.0)
    var_q, var_p = logvar_q.exp(), logvar_p.exp()
    kl = 0.5 * (logvar_p - logvar_q + (var_q + (mu_q - mu_p) ** 2) / (var_p + 1e-8) - 1.0)
    kl_fb = kl.clamp(min=free_bits).sum(dim=(1, 2, 3)).mean()
    raw = kl.sum(dim=(1, 2, 3)).mean()
    active = (kl > free_bits).float().mean()
    return kl_fb, raw, active


def kl_weight(epoch: int, beta_max: float = 2e-4, warmup_epochs: int = 5) -> float:
    """Linear KL warm-up over the first epochs (epoch is zero-based)."""
    if epoch < warmup_epochs:
        return beta_max * ((epoch + 1) / warmup_epochs)
    return beta_max


class CVAELoss(nn.Module):
    def __init__(self, lambda_sp: float = 0.1, lambda_vgg: float = 0.2, lambda_ssim: float = 0.1,
                 lambda_pm: float = 0.3, free_bits: float = 0.05):
        super().__init__()
        self.lambda_sp, self.lambda_vgg, self.lambda_ssim = lambda_sp, lambda_vgg, lambda_ssim
        self.lambda_pm, self.free_bits = lambda_pm, free_bits
        self.vgg = VGGPerceptualLoss()

    def reconstruction(self, pred_ac: torch.Tensor, target_ac: torch.Tensor, dc: torch.Tensor) -> dict:
        """L_rec for scaled AC tensors; dc is the scaled DC map."""
        pred_ac, target_ac = pred_ac.float(), target_ac.float()
        l_ac = F.l1_loss(pred_ac, target_ac)
        pred_rgb = coefficients_to_rgb01(dc, pred_ac, clip=8.0)
        target_rgb = coefficients_to_rgb01(dc, target_ac, clip=None)
        l_sp = F.l1_loss(pred_rgb, target_rgb)
        pred_img, target_img = pred_rgb.clamp(0, 1), target_rgb.clamp(0, 1)
        l_vgg = self.vgg(pred_img, target_img)
        l_ssim = ssim_loss(pred_img, target_img)
        total = l_ac + self.lambda_sp * l_sp + self.lambda_vgg * l_vgg + self.lambda_ssim * l_ssim
        return {"rec": total, "ac": l_ac, "sp": l_sp, "vgg": l_vgg, "ssim": l_ssim}

    def forward(self, model: nn.Module, dc: torch.Tensor, ac: torch.Tensor, beta: float) -> dict:
        """Full CVAE objective for one batch: posterior pass, KL and prior-mean pass."""
        pred_ac, mu_q, logvar_q, mu_p, logvar_p = model(dc, ac)
        post = self.reconstruction(pred_ac, ac, dc)
        kl_fb, kl_raw, active = kl_free_bits(mu_q, logvar_q, mu_p, logvar_p, self.free_bits)
        pm = self.reconstruction(model.generate_mean(dc), ac, dc)
        total = post["rec"] + beta * kl_fb + self.lambda_pm * pm["rec"]
        return {"loss": total, "rec": post["rec"], "ac": post["ac"], "kl": kl_fb, "kl_raw": kl_raw,
                "active": active, "pm": pm["rec"]}


# ---------------------------------------------------------------------------
# Refiner
# ---------------------------------------------------------------------------
class RefinerLoss(nn.Module):
    def __init__(self, lambda_vgg: float = 0.1, lambda_ssim: float = 0.1, lambda_grad: float = 1.0):
        super().__init__()
        self.lambda_vgg, self.lambda_ssim, self.lambda_grad = lambda_vgg, lambda_ssim, lambda_grad
        self.vgg = VGGPerceptualLoss()

    def forward(self, refined: torch.Tensor, target: torch.Tensor) -> dict:
        """refined, target: RGB in [0, 1]. L_pix uses the unclamped output."""
        l_pix = F.l1_loss(refined, target)
        r, t = refined.clamp(0, 1), target.clamp(0, 1)
        l_vgg = self.vgg(r, t)
        l_ssim = ssim_loss(r, t)
        l_grad = gradient_loss(r, t)
        total = l_pix + self.lambda_vgg * l_vgg + self.lambda_ssim * l_ssim + self.lambda_grad * l_grad
        return {"loss": total, "pix": l_pix, "vgg": l_vgg, "ssim": l_ssim, "grad": l_grad}
