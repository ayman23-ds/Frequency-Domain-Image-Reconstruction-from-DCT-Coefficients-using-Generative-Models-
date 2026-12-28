"""Evaluation metrics (Section 4.1.5).

All functions take RGB images in [0, 1] of shape [B, 3, H, W].

    PSNR, SSIM   fidelity (higher is better), per image
    LPIPS        perceptual distance with the AlexNet backbone (lower is better)
    FID          realism of a set of images, Inception-v3 features (lower is better)
    Blockiness   mean difference across block boundaries / inside blocks (about 1 for natural images)
"""

from __future__ import annotations

import os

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

        # The linear-layer weights shipped with lpips use the legacy torch format,
        # which torch.load refuses by default since PyTorch 2.6, so they are loaded here.
        self.net = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
        path = os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", "alex.pth")
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=False)
        self.net.eval()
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


def blockiness_sums(images: torch.Tensor, block: int = 8) -> torch.Tensor:
    """Sums and counts of the absolute neighbor differences across block boundaries and
    inside blocks: [boundary_sum, boundary_count, interior_sum, interior_count]."""
    d_x = (images[..., :, 1:] - images[..., :, :-1]).abs()
    d_y = (images[..., 1:, :] - images[..., :-1, :]).abs()
    col = torch.arange(images.shape[-1] - 1, device=images.device) % block == block - 1
    row = torch.arange(images.shape[-2] - 1, device=images.device) % block == block - 1
    boundary = torch.cat([d_x[..., :, col].flatten(), d_y[..., row, :].flatten()]).double()
    interior = torch.cat([d_x[..., :, ~col].flatten(), d_y[..., ~row, :].flatten()]).double()
    return torch.stack([boundary.sum(), torch.tensor(boundary.numel(), dtype=torch.float64, device=images.device),
                        interior.sum(), torch.tensor(interior.numel(), dtype=torch.float64, device=images.device)])


def blockiness(images: torch.Tensor, block: int = 8) -> float:
    """Ratio of the mean absolute difference between neighboring pixels across block
    boundaries to the one inside blocks, over a batch of images."""
    return blockiness_from_sums(blockiness_sums(images, block))


def blockiness_from_sums(sums: torch.Tensor) -> float:
    b_sum, b_cnt, i_sum, i_cnt = sums.tolist()
    return (b_sum / b_cnt) / max(i_sum / i_cnt, 1e-8)
