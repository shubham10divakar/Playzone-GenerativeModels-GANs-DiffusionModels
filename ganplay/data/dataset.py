"""Image dataset that reads a folder or a .zip (StyleGAN `dataset_tool.py` format compatible).

Optional labels come from `dataset.json` at the dataset root:
    {"labels": [["00000/img00000000.png", 3], ...]}
Integer labels become one-hot vectors; list labels are used as-is.
"""
from __future__ import annotations

import io
import json
import os
import zipfile

import numpy as np
import torch
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def center_crop_resize(img: Image.Image, res: int) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if s != res:
        img = img.resize((res, res), Image.LANCZOS)
    return img


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, path, resolution=None, use_labels=True, xflip=False, max_size=None, channels=3):
        self.path = path
        self.is_zip = os.path.isfile(path) and path.lower().endswith(".zip")
        self.channels = channels
        self._zip = None
        if self.is_zip:
            names = self._get_zip().namelist()
        elif os.path.isdir(path):
            names = [os.path.relpath(os.path.join(root, f), path).replace("\\", "/")
                     for root, _, files in os.walk(path) for f in files]
        else:
            raise FileNotFoundError(f"Dataset not found: {path}")
        self.files = sorted(n for n in names if os.path.splitext(n)[1].lower() in IMG_EXT)
        if not self.files:
            raise ValueError(f"No images found in {path}")
        if max_size is not None:
            self.files = self.files[:max_size]

        if resolution is None:
            with self._open(self.files[0]) as f:
                w, h = Image.open(f).size
            resolution = min(w, h)
        self.resolution = int(resolution)

        self.labels = self._load_labels() if use_labels else None
        self.c_dim = 0 if self.labels is None else self.labels.shape[1]
        self.xflip = xflip

    # -- io ------------------------------------------------------------------
    def _get_zip(self):
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.path)
        return self._zip

    def _open(self, name):
        if self.is_zip:
            return self._get_zip().open(name, "r")
        return open(os.path.join(self.path, name), "rb")

    def __getstate__(self):  # zip handles cannot be pickled to DataLoader workers
        return {**self.__dict__, "_zip": None}

    def _load_labels(self):
        try:
            with self._open("dataset.json") as f:
                labels = json.load(f).get("labels")
        except (KeyError, FileNotFoundError):
            return None
        if not labels:
            return None
        lut = dict(labels)
        raw = [lut.get(fname) for fname in self.files]
        if any(r is None for r in raw):
            raise ValueError("dataset.json is missing labels for some images")
        raw = np.array(raw)
        if raw.ndim == 1:  # integer class ids -> one-hot
            onehot = np.zeros([len(raw), int(raw.max()) + 1], dtype=np.float32)
            onehot[np.arange(len(raw)), raw.astype(np.int64)] = 1
            return onehot
        return raw.astype(np.float32)

    # -- dataset -------------------------------------------------------------
    def __len__(self):
        return len(self.files) * (2 if self.xflip else 1)

    def __getitem__(self, idx):
        n = len(self.files)
        flip = idx >= n
        idx = idx % n
        with self._open(self.files[idx]) as f:
            img = Image.open(io.BytesIO(f.read()))
            img = img.convert("RGB" if self.channels == 3 else "L")
        if img.size != (self.resolution, self.resolution):
            img = center_crop_resize(img, self.resolution)
        arr = np.asarray(img, dtype=np.uint8)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        arr = arr.transpose(2, 0, 1)
        if flip:
            arr = arr[:, :, ::-1]
        label = self.labels[idx] if self.labels is not None else np.zeros([0], dtype=np.float32)
        return torch.from_numpy(arr.copy()), torch.from_numpy(np.array(label, dtype=np.float32))

    def describe(self):
        return dict(path=self.path, num_images=len(self.files), resolution=self.resolution, c_dim=self.c_dim,
                    xflip=self.xflip)
