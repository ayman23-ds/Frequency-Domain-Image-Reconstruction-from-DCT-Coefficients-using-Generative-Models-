"""Extract the DCT coefficients of every image once and store them (Section 4.1.1).

Each image is resized to the target resolution (bicubic), encoded as JPEG at
quality 100 with 4:4:4 chroma sampling, and its DCT coefficients are read with
jpegio. The results are stored as int16 arrays in the ``data.root`` folder of the
config, one pair of arrays per split (see src/dcrec/data/dataset.py).

Example:
    python scripts/prepare_data.py --config configs/ffhq256.yaml \
        --train /content/FFHQ256_SPLITTED/train_folder \
        --val   /content/FFHQ256_SPLITTED/validation_folder \
        --test  /content/FFHQ256_SPLITTED/test_folder
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dcrec.data.dataset import split_paths  # noqa: E402
from dcrec.data.dct import AC_CHANNELS, N_COMPONENTS, extract_dct  # noqa: E402

IMAGE_EXT = (".png", ".jpg", ".jpeg")


def list_images(folder: str) -> list[str]:
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))
    if not files:
        raise FileNotFoundError(f"no images found in {folder}")
    return files


def _extract(path: str, resolution: int, quality: int):
    return extract_dct(path, resolution, quality)


def prepare_split(folder: str, split: str, root: str, resolution: int, quality: int, workers: int) -> None:
    files = list_images(folder)
    grid = resolution // 8
    paths = split_paths(root, split)
    dc_arr = np.lib.format.open_memmap(paths["dc"], mode="w+", dtype=np.int16, shape=(len(files), N_COMPONENTS, grid, grid))
    ac_arr = np.lib.format.open_memmap(paths["ac"], mode="w+", dtype=np.int16, shape=(len(files), AC_CHANNELS, grid, grid))

    fn = partial(_extract, resolution=resolution, quality=quality)
    full_paths = [os.path.join(folder, f) for f in files]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (dc, ac) in enumerate(tqdm(pool.map(fn, full_paths, chunksize=32), total=len(files), desc=split)):
            dc_arr[i] = dc
            ac_arr[i] = ac
    dc_arr.flush()
    ac_arr.flush()

    with open(paths["files"], "w") as f:
        f.write("\n".join(files) + "\n")
    print(f"{split}: {len(files)} images -> {paths['dc']}, {paths['ac']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--train", help="folder with the training images")
    parser.add_argument("--val", help="folder with the validation images")
    parser.add_argument("--test", help="folder with the test images")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data = cfg["data"]
    root = data["root"]
    os.makedirs(root, exist_ok=True)

    folders = {"train": args.train, "val": args.val, "test": args.test}
    if not any(folders.values()):
        parser.error("give at least one of --train, --val, --test")
    for split, folder in folders.items():
        if folder:
            prepare_split(folder, split, root, data["resolution"], data["jpeg"]["quality"], args.workers)


if __name__ == "__main__":
    main()
