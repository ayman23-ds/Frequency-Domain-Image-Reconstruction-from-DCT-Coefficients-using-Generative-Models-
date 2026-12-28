"""Train the conditional-prior CVAE (Section 3.6.1, Table 4.3).

Adam, learning rate reduced on plateau of the validation loss, KL warm-up over
the first epochs, gradient clipping at 1.0. The checkpoint of the last epoch is
the one used by the next stages.

Example:
    python scripts/train_cvae.py --config configs/ffhq256.yaml
    python scripts/train_cvae.py --config configs/ffhq256.yaml --resume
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
from dcrec.losses import CVAELoss, kl_weight  # noqa: E402
from dcrec.models.cvae import build_cvae  # noqa: E402
from dcrec.utils import (amp_dtype, autocast, checkpoint_path, get_device, load_config,  # noqa: E402
                         save_checkpoint, save_json, seed_everything)

LOG_KEYS = ("loss", "rec", "ac", "kl", "kl_raw", "active", "pm")


def run_epoch(model, criterion, loader, device, beta, dtype, optimizer=None, grad_clip=1.0, desc=""):
    train = optimizer is not None
    model.train(train)
    sums = {k: 0.0 for k in LOG_KEYS}
    pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    with torch.set_grad_enabled(train):
        for dc, ac in pbar:
            dc, ac = dc.to(device, non_blocking=True), ac.to(device, non_blocking=True)
            with autocast(device, dtype):
                out = criterion(model, dc, ac, beta)
            if train:
                optimizer.zero_grad(set_to_none=True)
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            for k in LOG_KEYS:
                sums[k] += out[k].item()
            pbar.set_postfix(loss=f"{out['loss'].item():.4f}", kl=f"{out['kl_raw'].item():.2f}")
    return {k: v / len(loader) for k, v in sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="continue from the saved checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 0))
    device = get_device()
    c, tr, data = cfg["cvae"], cfg["cvae"]["train"], cfg["data"]
    dtype = amp_dtype(tr["precision"], device)
    ckpt = checkpoint_path(cfg, "cvae.pt")

    train_loader = build_loader(data["root"], "train", tr["batch_size"], data["num_workers"])
    valid_loader = build_loader(data["root"], "val", data["eval_batch_size"], data["num_workers"])

    model = build_cvae(cfg).to(device)
    criterion = CVAELoss(c["loss"]["lambda_sp"], c["loss"]["lambda_vgg"], c["loss"]["lambda_ssim"],
                         c["loss"]["lambda_pm"], c["kl"]["free_bits"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tr["lr"], betas=(0.9, 0.999),
                                 weight_decay=tr["weight_decay"])
    pl = tr["plateau"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=pl["factor"], patience=pl["patience"], threshold=pl["threshold"],
        threshold_mode="abs", cooldown=pl["cooldown"], min_lr=pl["min_lr"])

    start, history = 0, []
    if args.resume and os.path.exists(ckpt):
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start, history = state["epoch"] + 1, state.get("history", [])
        print(f"Resumed from epoch {start}")

    print(f"CVAE: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters | device {device}")
    for epoch in range(start, tr["epochs"]):
        t0 = time.time()
        beta = kl_weight(epoch, c["kl"]["beta_max"], c["kl"]["warmup_epochs"])
        tag = f"{epoch + 1}/{tr['epochs']}"
        train_log = run_epoch(model, criterion, train_loader, device, beta, dtype, optimizer,
                              tr["grad_clip"], f"Train {tag}")
        with torch.no_grad():
            valid_log = run_epoch(model, criterion, valid_loader, device, beta, dtype, desc=f"Valid {tag}")
        scheduler.step(valid_log["loss"])

        history.append({"epoch": epoch + 1, "beta": beta, "lr": optimizer.param_groups[0]["lr"],
                        "train": train_log, "valid": valid_log})
        save_checkpoint({"epoch": epoch, "model_state_dict": model.state_dict(),
                         "optimizer_state_dict": optimizer.state_dict(),
                         "scheduler_state_dict": scheduler.state_dict(),
                         "history": history, "config": cfg}, ckpt)
        save_json(history, checkpoint_path(cfg, "cvae_history.json"))
        print(f"Epoch {tag} | beta {beta:.2e} | train {train_log['loss']:.4f} | valid {valid_log['loss']:.4f} "
              f"| valid prior-mean {valid_log['pm']:.4f} | KL {valid_log['kl_raw']:.1f} "
              f"| active {valid_log['active']:.2f} | lr {optimizer.param_groups[0]['lr']:.1e} "
              f"| {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
