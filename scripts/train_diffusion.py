"""Train one residual diffusion stage (Section 3.6.3, Table 4.3).

Stage 1 models the low- and mid-frequency residual given the condition c_d.
Stage 2 models the high-frequency residual given c_d and the true low+mid
residual perturbed with Gaussian noise. The two stages are trained independently.

AdamW with a linear warm-up, v-prediction with Min-SNR weighting, condition
dropout for classifier-free guidance, and an EMA of the weights. Validation uses
the EMA weights on a fixed validation subset with fixed timesteps and noise, and
the checkpoint with the lowest validation v-MSE is kept.

If the validation loss diverges, training stops without saving. Resume from the
best checkpoint with half the learning rate, as done in the thesis:
    python scripts/train_diffusion.py --config ... --stage 1 --resume best --lr 1e-4

Example:
    python scripts/train_diffusion.py --config configs/ffhq256.yaml --stage 1
    python scripts/train_diffusion.py --config configs/ffhq256.yaml --stage 2
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dcrec.data.dataset import build_loader  # noqa: E402
from dcrec.data.transforms import ChannelStats  # noqa: E402
from dcrec.diffusion.loss import channel_weights, diffusion_loss, drop_condition  # noqa: E402
from dcrec.models.cvae import build_cvae  # noqa: E402
from dcrec.models.refiner import build_refiner  # noqa: E402
from dcrec.models.unet import build_stage_unet  # noqa: E402
from dcrec.pipeline import Reconstructor, load_weights  # noqa: E402
from dcrec.utils import (amp_dtype, autocast, checkpoint_path, get_device, load_config,  # noqa: E402
                         save_checkpoint, save_json, seed_everything, stats_path)


def stage_io(stage: int, x0: torch.Tensor, cond: torch.Tensor, idx_lm, idx_h, cond_noise: float = 0.0):
    """Target and condition of a stage, from the normalized residual x0 [B, 189] and c_d [B, 192]."""
    lm = x0[:, idx_lm]
    if stage == 1:
        return lm, cond
    if cond_noise > 0:
        lm = lm + cond_noise * torch.randn_like(lm)
    return x0[:, idx_h], torch.cat([cond, lm], dim=1)


@torch.no_grad()
def validate(ema, rec, schedule, loader, stage, n_batches, device, dtype):
    """Unweighted v-MSE of the EMA network with fixed timesteps and noise."""
    ema.eval()
    g = torch.Generator(device=device).manual_seed(0)
    total, count = 0.0, 0
    for i, (dc, ac) in enumerate(loader):
        if i >= n_batches:
            break
        x0, cond, _, _ = rec.prepare_batch(dc.to(device), ac.to(device))
        tgt, extra = stage_io(stage, x0, cond, rec.idx_low_mid, rec.idx_high)
        t = torch.randint(0, schedule.T, (tgt.shape[0],), device=device, generator=g)
        noise = torch.randn(tgt.shape, device=device, generator=g)
        xt, _ = schedule.add_noise(tgt, t, noise)
        with autocast(device, dtype):
            pred = ema(torch.cat([xt, extra], 1), t)
        total += F.mse_loss(pred.float(), schedule.v_target(tgt, noise, t), reduction="sum").item()
        count += noise.numel()
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--cvae", help="CVAE checkpoint (default: <checkpoints>/cvae.pt)")
    parser.add_argument("--refiner", help="refiner checkpoint (default: <checkpoints>/refiner.pt)")
    parser.add_argument("--resume", choices=("last", "best"), help="continue from the last or the best checkpoint")
    parser.add_argument("--lr", type=float, help="learning rate (default: from the config)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 0))
    device = get_device()
    d, data = cfg["diffusion"], cfg["data"]
    sc = d[f"stage{args.stage}"]
    tr = sc["train"]
    lr = args.lr or tr["lr"]
    dtype = amp_dtype(tr["precision"], device)
    name = f"stage{args.stage}"
    last_p, best_p = checkpoint_path(cfg, f"{name}_last.pt"), checkpoint_path(cfg, f"{name}.pt")

    train_loader = build_loader(data["root"], "train", tr["batch_size"], data["num_workers"])
    valid_loader = build_loader(data["root"], "val", data["eval_batch_size"], data["num_workers"])

    # ---------------- frozen Phase I and statistics ----------------
    cvae = load_weights(build_cvae(cfg), args.cvae or checkpoint_path(cfg, "cvae.pt"))
    refiner = load_weights(build_refiner(cfg), args.refiner or checkpoint_path(cfg, "refiner.pt"))
    rec = Reconstructor(cvae.to(device).eval().requires_grad_(False), refiner.to(device).eval().requires_grad_(False),
                        res_stats=ChannelStats.load(stats_path(cfg, "residual_stats.pt"), d["residual_sigma_min"]),
                        cond_stats=ChannelStats.load(stats_path(cfg, "cond_stats.pt"), 1e-3),
                        timesteps=d["timesteps"], low_max=d["bands"]["low_max"], mid_max=d["bands"]["mid_max"])
    schedule = rec.schedule.to(device)
    idx = rec.idx_low_mid if args.stage == 1 else rec.idx_high
    weights = channel_weights(idx, d["channel_weights"]["luma"], d["channel_weights"]["chroma"]).to(device)
    cond_noise = sc.get("cond_noise_sigma", 0.0)

    # ---------------- network, EMA, optimizer ----------------
    net = build_stage_unet(cfg, args.stage).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=tr["weight_decay"])
    start, step, best, history = 0, 0, float("inf"), []
    if args.resume:
        path = last_p if args.resume == "last" else best_p
        state = torch.load(path, map_location=device, weights_only=False)
        net.load_state_dict(state["net"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        start, step, best, history = state["epoch"] + 1, state["step"], state["best_valid"], state["history"]
        history = [h for h in history if h["epoch"] <= start]
        print(f"Resumed from {path} (epoch {start}) | best valid {best:.5f} | lr {lr:.1e}")
    resume_step = step

    def set_lr():
        if step < tr["warmup_iters"]:
            cur = lr * (step + 1) / tr["warmup_iters"]
        elif resume_step > 0 and step - resume_step < tr["rewarmup_iters"]:
            cur = lr * (step - resume_step + 1) / tr["rewarmup_iters"]
        else:
            cur = lr
        for g in opt.param_groups:
            g["lr"] = cur

    def save(path, epoch):
        save_checkpoint({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                         "epoch": epoch, "step": step, "best_valid": best, "history": history,
                         "stage": args.stage, "config": cfg}, path)

    print(f"Stage {args.stage}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters | "
          f"cond dropout {sc['cond_dropout']} | cond noise {cond_noise} | lr {lr:.1e} | device {device}")

    for epoch in range(start, tr["epochs"]):
        net.train()
        t0, run_v, tag = time.time(), 0.0, f"{epoch + 1}/{tr['epochs']}"
        pbar = tqdm(train_loader, desc=f"Stage {args.stage} {tag}", leave=False, dynamic_ncols=True)
        for i, (dc, ac) in enumerate(pbar, 1):
            dc, ac = dc.to(device, non_blocking=True), ac.to(device, non_blocking=True)
            x0, cond, _, _ = rec.prepare_batch(dc, ac)
            tgt, extra = stage_io(args.stage, x0, cond, rec.idx_low_mid, rec.idx_high, cond_noise)
            extra = drop_condition(extra, sc["cond_dropout"])
            loss, per_sample = diffusion_loss(net, schedule, tgt, extra, weights, d["min_snr_gamma"], dtype)

            set_lr()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), tr["grad_clip"])
            opt.step()
            step += 1
            decay = min(d["ema_decay"], (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(pm, 1 - decay)
            run_v += per_sample.mean().item()
            pbar.set_postfix(v=f"{run_v / i:.4f}", lr=f"{opt.param_groups[0]['lr']:.1e}")

        vl = validate(ema, rec, schedule, valid_loader, args.stage, d["val_batches"], device, dtype)
        if best < float("inf") and vl > best * d["diverge_ratio"]:
            print(f"Stage {args.stage} epoch {tag}: validation {vl:.5f} > {d['diverge_ratio']} x best {best:.5f}. "
                  f"Training stopped without saving. Resume from the best checkpoint with a lower learning rate:\n"
                  f"  --resume best --lr {lr / 2:.1e}")
            break

        history.append({"epoch": epoch + 1, "train_v": run_v / len(train_loader), "valid": vl})
        is_best = vl < best
        if is_best:
            best = vl
        save(last_p, epoch)
        if is_best:
            save(best_p, epoch)
        save_json(history, checkpoint_path(cfg, f"{name}_history.json"))
        print(f"Stage {args.stage} epoch {tag} | train v-MSE {run_v / len(train_loader):.4f} | valid {vl:.5f} "
              f"| {(time.time() - t0) / 60:.1f} min" + ("  (best)" if is_best else ""))


if __name__ == "__main__":
    main()
