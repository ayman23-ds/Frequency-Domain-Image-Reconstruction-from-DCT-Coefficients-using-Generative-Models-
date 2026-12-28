"""Train the CNN refiner on the frozen CVAE (Section 3.6.2, Table 4.3).

The coarse image is the CVAE reconstruction with z = mu_p, computed on the fly.
Adam with a linear warm-up over the first iterations, then the learning rate is
reduced on plateau of the validation PSNR. The checkpoint with the highest
validation PSNR is kept.

Example:
    python scripts/train_refiner.py --config configs/ffhq256.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dcrec.data.dataset import build_loader  # noqa: E402
from dcrec.losses import RefinerLoss  # noqa: E402
from dcrec.metrics import psnr  # noqa: E402
from dcrec.models.cvae import build_cvae  # noqa: E402
from dcrec.models.refiner import build_refiner  # noqa: E402
from dcrec.pipeline import Reconstructor, load_weights  # noqa: E402
from dcrec.utils import (amp_dtype, autocast, checkpoint_path, get_device, load_config,  # noqa: E402
                         save_checkpoint, save_json, seed_everything)

LOG_KEYS = ("loss", "pix", "vgg", "ssim", "grad")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cvae", help="CVAE checkpoint (default: <checkpoints>/cvae.pt)")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 0))
    device = get_device()
    r, tr, data = cfg["refiner"], cfg["refiner"]["train"], cfg["data"]
    dtype = amp_dtype(tr["precision"], device)
    last_p, best_p = checkpoint_path(cfg, "refiner_last.pt"), checkpoint_path(cfg, "refiner.pt")

    train_loader = build_loader(data["root"], "train", tr["batch_size"], data["num_workers"])
    valid_loader = build_loader(data["root"], "val", data["eval_batch_size"], data["num_workers"])

    cvae = load_weights(build_cvae(cfg), args.cvae or checkpoint_path(cfg, "cvae.pt")).to(device).eval()
    cvae.requires_grad_(False)
    refiner = build_refiner(cfg).to(device)
    phase1 = Reconstructor(cvae, refiner)
    criterion = RefinerLoss(r["loss"]["lambda_vgg"], r["loss"]["lambda_ssim"], r["loss"]["lambda_grad"]).to(device)
    optimizer = torch.optim.Adam(refiner.parameters(), lr=tr["lr"], betas=(0.9, 0.999),
                                 weight_decay=tr["weight_decay"])
    pl = tr["plateau"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=pl["factor"], patience=pl["patience"], min_lr=pl["min_lr"])

    start, step, best, history = 0, 0, -float("inf"), []
    if args.resume and os.path.exists(last_p):
        state = torch.load(last_p, map_location=device, weights_only=False)
        refiner.load_state_dict(state["refiner_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start, step, best, history = state["epoch"] + 1, state["step"], state["best_psnr"], state["history"]
        print(f"Resumed from epoch {start} | best validation PSNR {best:.3f} dB")

    print(f"Refiner: {sum(p.numel() for p in refiner.parameters()) / 1e6:.2f}M parameters | device {device}")
    for epoch in range(start, tr["epochs"]):
        t0, tag = time.time(), f"{epoch + 1}/{tr['epochs']}"

        # ---------------- train ----------------
        refiner.train()
        sums = {k: 0.0 for k in LOG_KEYS}
        pbar = tqdm(train_loader, desc=f"Train {tag}", leave=False, dynamic_ncols=True)
        for dc, ac in pbar:
            dc, ac = dc.to(device, non_blocking=True), ac.to(device, non_blocking=True)
            coarse, target = phase1.coarse(dc), phase1.target(dc, ac)
            with autocast(device, dtype):
                refined = refiner(coarse)
            out = criterion(refined.float(), target)
            if not torch.isfinite(out["loss"]):
                raise RuntimeError(f"non-finite loss at iteration {step}")
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), tr["grad_clip"])
            if step < tr["warmup_iters"]:
                for g in optimizer.param_groups:
                    g["lr"] = tr["lr"] * (step + 1) / tr["warmup_iters"]
            step += 1
            optimizer.step()
            for k in LOG_KEYS:
                sums[k] += out[k].item()
            pbar.set_postfix(loss=f"{out['loss'].item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")
        train_log = {k: v / len(train_loader) for k, v in sums.items()}

        # ---------------- validation (fp32) ----------------
        refiner.eval()
        sums = {k: 0.0 for k in LOG_KEYS}
        coarse_psnr = refined_psnr = 0.0
        with torch.no_grad():
            for dc, ac in tqdm(valid_loader, desc=f"Valid {tag}", leave=False, dynamic_ncols=True):
                dc, ac = dc.to(device, non_blocking=True), ac.to(device, non_blocking=True)
                coarse, target = phase1.coarse(dc), phase1.target(dc, ac)
                refined = refiner(coarse)
                out = criterion(refined, target)
                for k in LOG_KEYS:
                    sums[k] += out[k].item()
                coarse_psnr += psnr(coarse, target).mean().item()
                refined_psnr += psnr(refined, target).mean().item()
        n = len(valid_loader)
        valid_log = {k: v / n for k, v in sums.items()}
        valid_log.update(coarse_psnr=coarse_psnr / n, psnr=refined_psnr / n)

        if step >= tr["warmup_iters"]:
            scheduler.step(valid_log["psnr"])
        history.append({"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"],
                        "train": train_log, "valid": valid_log})
        is_best = valid_log["psnr"] > best
        if is_best:
            best = valid_log["psnr"]
        state = {"epoch": epoch, "step": step, "refiner_state_dict": refiner.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                 "best_psnr": best, "history": history, "config": cfg}
        save_checkpoint(state, last_p)
        if is_best:
            save_checkpoint(state, best_p)
        save_json(history, checkpoint_path(cfg, "refiner_history.json"))
        print(f"Epoch {tag} | train {train_log['loss']:.4f} | valid {valid_log['loss']:.4f} "
              f"| PSNR coarse {valid_log['coarse_psnr']:.3f} -> refined {valid_log['psnr']:.3f} dB "
              f"| lr {optimizer.param_groups[0]['lr']:.1e} | {(time.time() - t0) / 60:.1f} min"
              + ("  (best)" if is_best else ""))


if __name__ == "__main__":
    main()
