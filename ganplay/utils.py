from __future__ import annotations

import math
import os
import re

import numpy as np
import torch
from PIL import Image


def to_uint8(img: torch.Tensor) -> np.ndarray:
    """[-1,1] NCHW tensor -> uint8 NHWC array."""
    img = (img.detach().float().clamp(-1, 1) + 1) * 127.5
    return img.round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def make_grid(img: torch.Tensor, nrow: int | None = None) -> np.ndarray:
    arr = to_uint8(img)
    n, h, w, c = arr.shape
    nrow = nrow or int(math.ceil(math.sqrt(n)))
    ncol = int(math.ceil(n / nrow))
    grid = np.zeros([ncol * h, nrow * w, c], dtype=np.uint8)
    for i in range(n):
        r, k = divmod(i, nrow)
        grid[r * h:(r + 1) * h, k * w:(k + 1) * w] = arr[i]
    return grid[:, :, 0] if c == 1 else grid


def save_grid(img: torch.Tensor, path: str, nrow: int | None = None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(make_grid(img, nrow)).save(path)


def next_run_dir(root: str, name: str) -> str:
    os.makedirs(root, exist_ok=True)
    ids = [int(m.group(1)) for d in os.listdir(root) if (m := re.match(r"^(\d+)-", d))]
    run_id = max(ids, default=-1) + 1
    path = os.path.join(root, f"{run_id:05d}-{name}")
    os.makedirs(path)
    return path


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
