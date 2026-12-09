"""Stratified train / val / test split of a class-per-subfolder image dataset.

Split BEFORE training any generator: the GAN must only ever see the train split, and the test split
must stay 100% real, otherwise downstream classifier results built on synthetic data are invalid.

    python -m ganplay split raw/plantvillage splits/plantvillage.json --ratios 0.8,0.1,0.1
    python -m ganplay prepare raw/plantvillage datasets/pv-train-256.zip --res 256 --labels subdirs \
        --split-file splits/plantvillage.json --split train

The JSON keeps paths relative to the source folder, so the same split can be reused by a classifier.
"""
from __future__ import annotations

import json
import os
import random

from .dataset import IMG_EXT


def list_class_images(src: str) -> dict[str, list[str]]:
    """{class_name: sorted relative paths} for images one level below `src`."""
    out: dict[str, list[str]] = {}
    for root, _, files in os.walk(src):
        rel_root = os.path.relpath(root, src).replace("\\", "/")
        if rel_root == ".":
            continue  # files directly in src have no class
        cls = rel_root.split("/")[0]
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                out.setdefault(cls, []).append(f"{rel_root}/{f}")
    return {k: sorted(v) for k, v in sorted(out.items())}


def make_split(src: str, dest: str, ratios=(0.8, 0.1, 0.1), names=("train", "val", "test"), seed: int = 0,
               min_per_split: int = 1) -> dict:
    if len(ratios) != len(names):
        raise ValueError(f"{len(ratios)} ratios for {len(names)} split names")
    total = sum(ratios)
    ratios = [r / total for r in ratios]
    per_class = list_class_images(src)
    if len(per_class) < 2:
        raise ValueError(f"{src}: need images grouped into >=2 class sub-folders")
    rng = random.Random(seed)
    splits = {n: [] for n in names}
    counts = {}
    for cls, files in per_class.items():
        files = files[:]
        rng.shuffle(files)
        n = len(files)
        # every non-train split gets at least `min_per_split` images (when the class is big enough)
        sizes = [max(min_per_split, round(n * r)) if i and n > len(names) * min_per_split else round(n * r)
                 for i, r in enumerate(ratios)]
        sizes[0] = n - sum(sizes[1:])
        start = 0
        counts[cls] = {}
        for name, size in zip(names, sizes):
            splits[name] += files[start:start + size]
            counts[cls][name] = size
            start += size
    meta = dict(source=os.path.basename(os.path.normpath(src)), seed=seed, ratios=dict(zip(names, ratios)),
                class_names=list(per_class), counts=counts, splits={k: sorted(v) for k, v in splits.items()})
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    with open(dest, "w") as f:
        json.dump(meta, f)
    tot = {n: len(v) for n, v in splits.items()}
    print(f"{len(per_class)} classes, {sum(tot.values())} images -> " +
          ", ".join(f"{k} {v}" for k, v in tot.items()) + f"  ({dest})")
    return meta


def load_split(path: str, name: str) -> tuple[list[str], list[str]]:
    """(relative file list, class_names) of one split."""
    with open(path) as f:
        meta = json.load(f)
    if name not in meta["splits"]:
        raise KeyError(f"split '{name}' not in {path} (has {list(meta['splits'])})")
    return meta["splits"][name], meta["class_names"]
