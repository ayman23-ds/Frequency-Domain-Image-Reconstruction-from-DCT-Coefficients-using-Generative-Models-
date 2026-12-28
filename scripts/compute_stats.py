"""Compute the normalization statistics of the diffusion stages (Section 3.6.3).

The frozen CVAE and refiner are applied to the training images. The per-channel
mean and standard deviation of the AC residual R = A - A_ref (189 channels) and
of the condition [D_s ; s(A_ref)] (192 channels) are computed once and kept
fixed for training, validation and inference.

Example:
    python scripts/compute_stats.py --config configs/ffhq256.yaml
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dcrec.data.dataset import build_loader  # noqa: E402
from dcrec.data.transforms import ChannelStats, signed_exp, signed_log  # noqa: E402
from dcrec.models.cvae import build_cvae  # noqa: E402
from dcrec.models.refiner import build_refiner  # noqa: E402
from dcrec.pipeline import Reconstructor, load_weights  # noqa: E402
from dcrec.utils import checkpoint_path, get_device, load_config, stats_path  # noqa: E402


class Accumulator:
    """Running per-channel sums in float64 over the batch and spatial axes."""

    def __init__(self):
        self.s1 = self.s2 = None
        self.count = 0

    def update(self, x: torch.Tensor) -> None:
        x = x.double()
        if self.s1 is None:
            self.s1 = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
            self.s2 = torch.zeros_like(self.s1)
        self.s1 += x.sum(dim=(0, 2, 3))
        self.s2 += (x ** 2).sum(dim=(0, 2, 3))
        self.count += x.shape[0] * x.shape[2] * x.shape[3]

    def stats(self, std_min: float) -> ChannelStats:
        mean = self.s1 / self.count
        std = (self.s2 / self.count - mean ** 2).clamp_min(0).sqrt()
        return ChannelStats(mean.cpu(), std.cpu(), std_min)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cvae", help="CVAE checkpoint (default: <checkpoints>/cvae.pt)")
    parser.add_argument("--refiner", help="refiner checkpoint (default: <checkpoints>/refiner.pt)")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="use only the first N training batches (default: the whole training set)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    data = cfg["data"]
    cvae = load_weights(build_cvae(cfg), args.cvae or checkpoint_path(cfg, "cvae.pt"))
    refiner = load_weights(build_refiner(cfg), args.refiner or checkpoint_path(cfg, "refiner.pt"))
    phase1 = Reconstructor(cvae.to(device).eval(), refiner.to(device).eval())

    loader = build_loader(data["root"], "train", data["eval_batch_size"], data["num_workers"], shuffle=False)
    total = min(len(loader), args.max_batches) if args.max_batches else len(loader)
    res_acc, cond_acc = Accumulator(), Accumulator()
    with torch.no_grad():
        for i, (dc, ac) in enumerate(tqdm(loader, total=total, desc="Statistics")):
            if i >= total:
                break
            dc, ac = dc.to(device), ac.to(device)
            _, ac_ref = phase1.phase1(dc)
            res_acc.update(signed_exp(ac, None) - ac_ref)
            cond_acc.update(torch.cat([dc, signed_log(ac_ref)], dim=1))

    os.makedirs(cfg["paths"]["stats"], exist_ok=True)
    res = res_acc.stats(cfg["diffusion"]["residual_sigma_min"])
    cond = cond_acc.stats(1e-3)
    res.save(stats_path(cfg, "residual_stats.pt"))
    cond.save(stats_path(cfg, "cond_stats.pt"))
    print(f"Saved to {cfg['paths']['stats']} ({res_acc.count:,} values per channel)")
    print(f"Residual std: min {res.std.min():.3f} | median {res.std.median():.3f} | max {res.std.max():.3f}")


if __name__ == "__main__":
    main()
