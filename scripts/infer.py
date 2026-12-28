"""Reconstruct images from their DC coefficients only (Algorithm 1).

The input is either a folder of images, whose DC coefficients are extracted
(the AC coefficients are discarded), or a split of the prepared dataset.
For every image the script saves the final reconstruction and, optionally, the
DC-only input, the Phase I output and the ground truth.

Example:
    python scripts/infer.py --config configs/ffhq256.yaml --input my_faces/ --out outputs/demo
    python scripts/infer.py --config configs/ffhq256.yaml --split test --num 16 --save-all
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dcrec.data.dataset import DCTDataset  # noqa: E402
from dcrec.data.dct import extract_dct  # noqa: E402
from dcrec.data.transforms import signed_log  # noqa: E402
from dcrec.pipeline import build_reconstructor  # noqa: E402
from dcrec.utils import amp_dtype, checkpoint_path, get_device, load_config, stats_path  # noqa: E402

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


class ImageFolderDCT(torch.utils.data.Dataset):
    """Scaled DC and AC coefficients of the images in a folder (resized like the training data)."""

    def __init__(self, folder: str, resolution: int):
        self.paths = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))
        if not self.paths:
            raise FileNotFoundError(f"no images found in {folder}")
        self.files = [os.path.basename(p) for p in self.paths]
        self.resolution = resolution

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        dc, ac = extract_dct(self.paths[i], self.resolution)
        return signed_log(torch.from_numpy(dc.astype(np.float32))), signed_log(torch.from_numpy(ac.astype(np.float32)))


def save_image(x: torch.Tensor, path: str) -> None:
    arr = (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="folder of images")
    src.add_argument("--split", choices=("train", "val", "test"), help="split of the prepared dataset")
    parser.add_argument("--num", type=int, help="number of images from the split (default: all)")
    parser.add_argument("--out", help="output folder (default: <outputs>/samples)")
    parser.add_argument("--checkpoints", help="folder with the checkpoints and stats/ (default: from the config)")
    parser.add_argument("--g1", type=float, help="guidance scale of Stage 1")
    parser.add_argument("--g2", type=float, help="guidance scale of Stage 2")
    parser.add_argument("--band-weights", type=float, nargs=3, metavar=("LOW", "MID", "HIGH"))
    parser.add_argument("--steps", type=int, help="DDIM steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-all", action="store_true", help="also save DC-only, Phase I and ground truth")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.checkpoints:
        cfg["paths"]["checkpoints"] = args.checkpoints
        cfg["paths"]["stats"] = os.path.join(args.checkpoints, "stats")
    inf = cfg["inference"]
    g1 = args.g1 if args.g1 is not None else inf["guidance"]["stage1"]
    g2 = args.g2 if args.g2 is not None else inf["guidance"]["stage2"]
    bw = args.band_weights or [inf["band_weights"][k] for k in ("low", "mid", "high")]
    steps = args.steps or inf["steps"]
    device = get_device()
    dtype = amp_dtype("bf16", device)

    rec = build_reconstructor(cfg, checkpoint_path(cfg, "cvae.pt"), checkpoint_path(cfg, "refiner.pt"),
                              checkpoint_path(cfg, "stage1.pt"), checkpoint_path(cfg, "stage2.pt"),
                              stats_path(cfg, "residual_stats.pt"), stats_path(cfg, "cond_stats.pt")).to(device).eval()

    if args.input:
        dataset = ImageFolderDCT(args.input, cfg["data"]["resolution"])
        files = dataset.files
    else:
        dataset = DCTDataset(cfg["data"]["root"], args.split)
        files = dataset.files or [f"{i:05d}.png" for i in range(len(dataset))]
        if args.num:
            dataset, files = Subset(dataset, range(min(args.num, len(dataset)))), files[:args.num]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    out = args.out or os.path.join(cfg["paths"]["outputs"], "samples")
    os.makedirs(out, exist_ok=True)
    print(f"{len(files)} images | g1 {g1} | g2 {g2} | band weights {bw} | {steps} steps -> {out}")

    k = 0
    with torch.no_grad():
        for bi, (dc, ac) in enumerate(tqdm(loader, desc="Reconstruct")):
            dc, ac = dc.to(device), ac.to(device)
            res = rec(dc, band_weights=bw, g1=g1, g2=g2, steps=steps, clip_x0=inf["clip_x0"],
                      seed=args.seed * 100000 + bi, autocast_dtype=dtype)
            images = {"final": res["final"]}
            if args.save_all:
                images.update(dc_only=rec.dc_only(dc), phase1=res["phase1"], target=rec.target(dc, ac))
            for i in range(dc.shape[0]):
                stem = os.path.splitext(files[k])[0]
                for name, x in images.items():
                    suffix = "" if name == "final" else f"_{name}"
                    save_image(x[i], os.path.join(out, f"{stem}{suffix}.png"))
                k += 1


if __name__ == "__main__":
    main()
