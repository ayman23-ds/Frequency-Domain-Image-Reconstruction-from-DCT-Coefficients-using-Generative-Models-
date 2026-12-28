"""Evaluate the reconstructions (Section 4.1.5).

PSNR, SSIM, LPIPS (AlexNet) and blockiness on the test split for:
    dc_only   all AC coefficients set to zero
    cvae      CVAE prior-mean reconstruction
    phase1    CVAE + refiner (reference reconstruction)
    final     complete pipeline (Phase I + residual diffusion)

With --fid-real, FID is also computed between the reconstructions of the
validation and test splits (10,000 images for FFHQ) and 10,000 randomly chosen
training images, read from the given folder of original images.

Example:
    python scripts/evaluate.py --config configs/ffhq256.yaml
    python scripts/evaluate.py --config configs/ffhq256.yaml --fid-real /content/FFHQ256_SPLITTED/train_folder
    python scripts/evaluate.py --config configs/ffhq256.yaml --phase1-only
"""

from __future__ import annotations

import argparse
import copy
import os
import sys

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dcrec.data.dataset import build_loader  # noqa: E402
from dcrec.metrics import FID, LPIPS, blockiness_from_sums, blockiness_sums, psnr, ssim_per_image  # noqa: E402
from dcrec.pipeline import build_reconstructor  # noqa: E402
from dcrec.utils import amp_dtype, checkpoint_path, get_device, load_config, save_json, stats_path  # noqa: E402

IMAGE_EXT = (".png", ".jpg", ".jpeg")


class RealImages(Dataset):
    """Original training images for the FID reference set."""

    def __init__(self, folder: str, n: int, resolution: int, seed: int = 0):
        paths = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))
        perm = torch.randperm(len(paths), generator=torch.Generator().manual_seed(seed))
        self.paths = [paths[i] for i in perm[:n]]
        self.resolution = resolution

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if img.size != (self.resolution, self.resolution):
            img = img.resize((self.resolution, self.resolution), Image.BICUBIC)
        return to_tensor(img)


def reconstruct(rec, dc, phase1_only, kw):
    """All the evaluated reconstructions of a batch, in [0, 1]."""
    out = {"dc_only": rec.dc_only(dc), "cvae": rec.coarse(dc)}
    res = rec(dc, **kw) if not phase1_only else {"phase1": rec.phase1(dc)[0]}
    out["phase1"] = res["phase1"]
    if "final" in res:
        out["final"] = res["final"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoints", help="folder with the checkpoints and stats/ (default: from the config)")
    parser.add_argument("--phase1-only", action="store_true", help="evaluate without the diffusion stages")
    parser.add_argument("--num-batches", type=int, help="only the first N test batches (quick check)")
    parser.add_argument("--fid-real", help="folder of the original training images (enables FID)")
    parser.add_argument("--fid-n", type=int, default=10_000, help="number of real and generated images for FID")
    parser.add_argument("--g1", type=float)
    parser.add_argument("--g2", type=float)
    parser.add_argument("--band-weights", type=float, nargs=3, metavar=("LOW", "MID", "HIGH"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="JSON file for the results (default: <outputs>/metrics.json)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.checkpoints:
        cfg["paths"]["checkpoints"] = args.checkpoints
        cfg["paths"]["stats"] = os.path.join(args.checkpoints, "stats")
    inf, data = cfg["inference"], cfg["data"]
    device = get_device()
    kw = dict(band_weights=args.band_weights or [inf["band_weights"][k] for k in ("low", "mid", "high")],
              g1=args.g1 if args.g1 is not None else inf["guidance"]["stage1"],
              g2=args.g2 if args.g2 is not None else inf["guidance"]["stage2"],
              steps=inf["steps"], clip_x0=inf["clip_x0"], autocast_dtype=amp_dtype("bf16", device))

    if args.phase1_only:
        rec = build_reconstructor(cfg, checkpoint_path(cfg, "cvae.pt"), checkpoint_path(cfg, "refiner.pt"))
    else:
        rec = build_reconstructor(cfg, checkpoint_path(cfg, "cvae.pt"), checkpoint_path(cfg, "refiner.pt"),
                                  checkpoint_path(cfg, "stage1.pt"), checkpoint_path(cfg, "stage2.pt"),
                                  stats_path(cfg, "residual_stats.pt"), stats_path(cfg, "cond_stats.pt"))
    rec = rec.to(device).eval()
    lpips_fn = LPIPS().to(device)

    # ---------------- FID reference ----------------
    fids = None
    if args.fid_real:
        reference = FID(device)
        real = DataLoader(RealImages(args.fid_real, args.fid_n, data["resolution"]), batch_size=250, num_workers=4)
        with torch.no_grad():
            for x in tqdm(real, desc="FID reference"):
                reference.update(x.to(device), real=True)
        fids = {}

    # ---------------- reconstructions ----------------
    scores, block, n_fid = {}, {}, 0
    splits = ["val", "test"] if args.fid_real else ["test"]
    with torch.no_grad():
        for split in splits:
            loader = build_loader(data["root"], split, data["eval_batch_size"], data["num_workers"])
            for bi, (dc, ac) in enumerate(tqdm(loader, desc=split)):
                if args.num_batches is not None and bi >= args.num_batches:
                    break
                evaluate_split = split == "test"
                need_fid = fids is not None and n_fid < args.fid_n
                if not (evaluate_split or need_fid):
                    break
                dc, ac = dc.to(device), ac.to(device)
                offset = 0 if split == "test" else 5000
                outs = reconstruct(rec, dc, args.phase1_only, {**kw, "seed": args.seed * 100000 + offset + bi})

                if evaluate_split:
                    target = rec.target(dc, ac)
                    outs_eval = {"target": target, **outs}
                    for m, img in outs_eval.items():
                        s = scores.setdefault(m, {"psnr": [], "ssim": [], "lpips": []})
                        if m != "target":
                            s["psnr"].append(psnr(img, target).cpu())
                            s["ssim"].append(ssim_per_image(img, target).cpu())
                            s["lpips"].append(lpips_fn(img, target).cpu())
                        sums = blockiness_sums(img)
                        block[m] = block[m] + sums if m in block else sums
                if need_fid:
                    take = min(dc.shape[0], args.fid_n - n_fid)
                    for m, img in outs.items():
                        if m not in fids:
                            fids[m] = copy.deepcopy(reference)
                        fids[m].update(img[:take], real=False)
                    n_fid += take

    # ---------------- results ----------------
    settings = {k: v for k, v in kw.items() if k != "autocast_dtype"}
    results = {"n_test": int(torch.cat(scores["dc_only"]["psnr"]).numel()), "settings": settings}
    print(f"\n{'Method':<10}{'PSNR':>9}{'SSIM':>9}{'LPIPS':>9}{'Block.':>12}" + (f"{'FID':>9}" if fids else ""))
    for m in ["target", "dc_only", "cvae", "phase1", "final"]:
        if m not in scores:
            continue
        r = {k: torch.cat(v).mean().item() for k, v in scores[m].items() if v}
        r["blockiness"] = blockiness_from_sums(block[m])
        if fids and m in fids:
            r["fid"] = fids[m].compute()
        results[m] = r
        line = f"{m:<10}" + "".join(f"{r[k]:>9.4f}" if k in r else f"{'-':>9}" for k in ("psnr", "ssim", "lpips"))
        line += f"{r['blockiness']:>12.3f}" + (f"{r['fid']:>9.2f}" if "fid" in r else "")
        print(line)
    if fids:
        results["fid_images"] = n_fid
        print(f"FID: {n_fid:,} reconstructions (val + test) vs {args.fid_n:,} training images")

    out = args.out or os.path.join(cfg["paths"]["outputs"], "metrics.json")
    save_json(results, out)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
