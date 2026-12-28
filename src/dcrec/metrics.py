"""Evaluation metrics (Section 4.1.5).

All functions take RGB images in [0, 1] of shape [B, 3, H, W].

    PSNR, SSIM   fidelity (higher is better), per image
    LPIPS        perceptual distance with the AlexNet backbone (lower is better)
    FID          realism of a set of images, Inception-v3 features (lower is better)
    Blockiness   mean difference across block boundaries / inside blocks (about 1 for natural images)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from pytorch_msssim import ssim


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Per-image PSNR in dB [B]."""
    mse = ((pred.clamp(0, 1) - target.clamp(0, 1)) ** 2).mean(dim=(1, 2, 3))
    return 10.0 * torch.log10(1.0 / (mse + eps))


def ssim_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-image SSIM [B]."""
    return ssim(pred.clamp(0, 1), target.clamp(0, 1), data_range=1.0, size_average=False)


class LPIPS(nn.Module):
    """LPIPS with the AlexNet backbone; returns per-image distances [B]."""

    def __init__(self):
        super().__init__()
        import lpips

        self.net = lpips.LPIPS(net="alex", verbose=False).eval()
        for p in self.net.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.net(pred.clamp(0, 1) * 2 - 1, target.clamp(0, 1) * 2 - 1).view(-1)


class FID:
    """Frechet Inception Distance between real and generated image sets.

    Protocol of the thesis: 10,000 reconstructions (validation and test images)
    against 10,000 training images.
    """

    def __init__(self, device=None):
        from torchmetrics.image.fid import FrechetInceptionDistance

        self.metric = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=False)
        if device is not None:
            self.metric = self.metric.to(device)

    @torch.no_grad()
    def update(self, images: torch.Tensor, real: bool) -> None:
        self.metric.update(images.clamp(0, 1), real=real)

    def compute(self) -> float:
        return self.metric.compute().item()

    def reset_fake(self) -> None:
        """Keep the real features and clear the generated ones."""
        self.metric.reset()


def blockiness(images: torch.Tensor, block: int = 8) -> float:
    """Ratio of the mean absolute difference between neighboring pixels across block
    boundaries to the one inside blocks, over a batch of images."""
    d_x = (images[..., :, 1:] - images[..., :, :-1]).abs()
    d_y = (images[..., 1:, :] - images[..., :-1, :]).abs()
    col = torch.arange(images.shape[-1] - 1, device=images.device) % block == block - 1
    row = torch.arange(images.shape[-2] - 1, device=images.device) % block == block - 1
    boundary = torch.cat([d_x[..., :, col].flatten(), d_y[..., row, :].flatten()]).mean()
    interior = torch.cat([d_x[..., :, ~col].flatten(), d_y[..., ~row, :].flatten()]).mean()
    return (boundary / interior.clamp_min(1e-8)).item()
