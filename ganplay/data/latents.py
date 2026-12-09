"""Pre-encoded SD-VAE latents for latent-space GANs (GAT).

    python -m ganplay encode datasets/pv-train-256.zip datasets/pv-train-256-sdvae.npy

writes
    <out>.npy   float16 [N, 8, H/8, W/8] posterior moments (mean, std) - memory-mapped while training
    <out>.json  {labels: [N] class ids or null, class_names, source, vae, resolution, xflip}

With xflip (default) each image is stored twice (original + mirrored), like `mirror: true` for pixel GANs.
Latents are sampled from the posterior every time they are read (mean + std * eps) and scaled by 0.18215.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from tqdm import tqdm

SD_SCALE = 0.18215


def _meta_path(path: str) -> str:
    return os.path.splitext(path)[0] + ".json"


@torch.no_grad()
def encode_dataset(src: str, dest: str, vae: str = "sd-vae-ft-mse", resolution: int | None = None,
                   xflip: bool = True, batch: int = 32, device: str = "cuda", workers: int = 2):
    from ..diffusion.vae import load_vae
    from ..zoo import resolve
    from .dataset import ImageDataset

    ds = ImageDataset(src, resolution=resolution, use_labels=True, xflip=False)
    if ds.resolution % 8:
        raise ValueError(f"resolution {ds.resolution} must be divisible by 8")
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    net = load_vae(resolve(vae), device=dev, dtype=dtype)
    n = len(ds.files)
    lat = ds.resolution // 8
    total = n * (2 if xflip else 1)
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    tmp = dest + ".part.npy"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(total, 8, lat, lat))
    labels = None if ds.labels is None else ds.labels.argmax(1).astype(np.int64)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    i = 0
    for img, _ in tqdm(loader, desc="encode", unit_scale=batch):
        x = img.to(dev).to(dtype) / 127.5 - 1
        views = [x, x.flip(3)] if xflip else [x]
        for v_idx, v in enumerate(views):
            mean, std = net.encode(v)
            arr[v_idx * n + i: v_idx * n + i + len(x)] = torch.cat([mean, std], 1).float().cpu().numpy()
        i += len(x)
    arr.flush()
    del arr
    os.replace(tmp, dest)
    class_names = None
    try:
        with ds._open("dataset.json") as f:
            class_names = json.load(f).get("class_names")
    except (KeyError, FileNotFoundError):
        pass
    meta = dict(source=os.path.abspath(src), vae=vae, resolution=ds.resolution, xflip=xflip, num_images=n,
                labels=None if labels is None else (np.concatenate([labels, labels]) if xflip else labels).tolist(),
                class_names=class_names, scale=SD_SCALE)
    with open(_meta_path(dest), "w") as f:
        json.dump(meta, f)
    print(f"wrote {total} latents [{8}x{lat}x{lat}] -> {dest}" + (f" ({len(class_names)} classes)" if class_names else ""))
    return dest


class LatentDataset(torch.utils.data.Dataset):
    """Items: (moments float16 [8, h, w], one-hot label float32 [c_dim] or [0])."""

    def __init__(self, path: str, use_labels: bool = True, max_size: int | None = None):
        self.path = path
        with open(_meta_path(path)) as f:
            self.meta = json.load(f)
        self._arr = None
        shape = np.load(path, mmap_mode="r").shape
        self.n = shape[0] if max_size is None else min(max_size, shape[0])
        self.latent_resolution = shape[-1]
        self.resolution = self.meta["resolution"]
        self.source = self.meta.get("source")
        self.class_names = self.meta.get("class_names")
        lab = self.meta.get("labels") if use_labels else None
        if lab is not None:
            ids = np.asarray(lab, dtype=np.int64)
            self.labels = np.eye(int(ids.max()) + 1, dtype=np.float32)[ids]
        else:
            self.labels = None
        self.c_dim = 0 if self.labels is None else self.labels.shape[1]

    def _get(self):
        if self._arr is None:
            self._arr = np.load(self.path, mmap_mode="r")
        return self._arr

    def __getstate__(self):
        return {**self.__dict__, "_arr": None}

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        x = torch.from_numpy(np.array(self._get()[idx]))
        c = self.labels[idx] if self.labels is not None else np.zeros([0], np.float32)
        return x, torch.from_numpy(c)

    def describe(self):
        return dict(path=self.path, num_latents=self.n, latent_resolution=self.latent_resolution,
                    resolution=self.resolution, c_dim=self.c_dim, source=self.source, vae=self.meta.get("vae"))


def sample_posterior(moments: torch.Tensor, scale: float = SD_SCALE) -> torch.Tensor:
    mean, std = moments.float().chunk(2, dim=1)
    return (mean + std * torch.randn_like(mean)) * scale
