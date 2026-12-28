"""Dataset of stored DCT coefficients (Section 4.1.1).

The coefficients of each split are extracted once by ``scripts/prepare_data.py``
and stored as 16-bit integer arrays:

    <root>/<split>_dc.npy      [N, 3, H, W]     int16
    <root>/<split>_ac.npy      [N, 189, H, W]   int16
    <root>/<split>_files.txt   one image file name per line, in the same order

The arrays are memory-mapped, and the signed-logarithmic scaling is applied when
each sample is loaded.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .transforms import signed_log

SPLITS = ("train", "val", "test")


def split_paths(root: str, split: str) -> dict[str, str]:
    return {
        "dc": os.path.join(root, f"{split}_dc.npy"),
        "ac": os.path.join(root, f"{split}_ac.npy"),
        "files": os.path.join(root, f"{split}_files.txt"),
    }


class DCTDataset(Dataset):
    """Returns the scaled DC map D_s [3, H, W] and AC tensor A_s [189, H, W]."""

    def __init__(self, root: str, split: str):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        paths = split_paths(root, split)
        self.dc = np.load(paths["dc"], mmap_mode="r")
        self.ac = np.load(paths["ac"], mmap_mode="r")
        if len(self.dc) != len(self.ac):
            raise ValueError(f"{split}: {len(self.dc)} DC maps but {len(self.ac)} AC tensors")
        self.files = None
        if os.path.exists(paths["files"]):
            with open(paths["files"]) as f:
                self.files = [line.strip() for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.dc)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        dc = torch.from_numpy(np.asarray(self.dc[idx], dtype=np.float32))
        ac = torch.from_numpy(np.asarray(self.ac[idx], dtype=np.float32))
        return signed_log(dc), signed_log(ac)


def build_loader(root: str, split: str, batch_size: int, num_workers: int = 4,
                 shuffle: bool | None = None) -> DataLoader:
    """Training split: shuffled, last incomplete batch dropped. Other splits: in order."""
    train = split == "train"
    return DataLoader(
        DCTDataset(root, split),
        batch_size=batch_size,
        shuffle=train if shuffle is None else shuffle,
        drop_last=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0 and train,
    )
