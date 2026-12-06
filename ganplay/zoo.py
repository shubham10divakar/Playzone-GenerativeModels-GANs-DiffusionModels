"""Catalog of pretrained GAN checkpoints (all URLs verified reachable on 2026-12-06).

native=True   -> loads into ganplay's pure-PyTorch models: sample / inspect / fine-tune here.
native=False  -> only runs with the official repo (third_party/), which needs its CUDA ops.
"""
from __future__ import annotations

import os
import urllib.request

from tqdm import tqdm

_SG2 = "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files"
_SG3 = "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files"
_XL = "https://s3.eu-central-1.amazonaws.com/avg-projects/stylegan_xl/models"
_PG = "https://s3.eu-central-1.amazonaws.com/avg-projects/projected_gan/models"
_R3 = "https://huggingface.co/brownvc"

CATALOG = {
    # ---- StyleGAN2 (native) ------------------------------------------------------------
    "stylegan2-ffhq-256": dict(family="stylegan2", res=256, url=f"{_SG2}/stylegan2-ffhq-256x256.pkl", native=True,
                               notes="Faces. Best starting point on a 12 GB GPU."),
    "stylegan2-ffhq-512": dict(family="stylegan2", res=512, url=f"{_SG2}/stylegan2-ffhq-512x512.pkl", native=True,
                               notes="Faces 512."),
    "stylegan2-ffhq-1024": dict(family="stylegan2", res=1024, url=f"{_SG2}/stylegan2-ffhq-1024x1024.pkl",
                                native=True, notes="Faces 1024 (original paper model)."),
    "stylegan2-celebahq-256": dict(family="stylegan2", res=256, url=f"{_SG2}/stylegan2-celebahq-256x256.pkl",
                                   native=True, notes="Celebrity faces."),
    "stylegan2-lsundog-256": dict(family="stylegan2", res=256, url=f"{_SG2}/stylegan2-lsundog-256x256.pkl",
                                  native=True, notes="Dogs (diverse, non-aligned) - good generic source."),
    "stylegan2-afhqv2-512": dict(family="stylegan2", res=512, url=f"{_SG2}/stylegan2-afhqv2-512x512.pkl",
                                 native=True, notes="Animal faces (cat/dog/wild)."),
    "stylegan2-afhqcat-512": dict(family="stylegan2", res=512, url=f"{_SG2}/stylegan2-afhqcat-512x512.pkl",
                                  native=True, notes="Cat faces."),
    "stylegan2-afhqdog-512": dict(family="stylegan2", res=512, url=f"{_SG2}/stylegan2-afhqdog-512x512.pkl",
                                  native=True, notes="Dog faces."),
    "stylegan2-afhqwild-512": dict(family="stylegan2", res=512, url=f"{_SG2}/stylegan2-afhqwild-512x512.pkl",
                                   native=True, notes="Wild animal faces."),
    "stylegan2-metfaces-1024": dict(family="stylegan2", res=1024, url=f"{_SG2}/stylegan2-metfaces-1024x1024.pkl",
                                    native=True, notes="Paintings of faces (ADA few-shot transfer from FFHQ)."),
    "stylegan2-brecahad-512": dict(family="stylegan2", res=512, url=f"{_SG2}/stylegan2-brecahad-512x512.pkl",
                                   native=True, notes="Histopathology crops (ADA)."),
    "stylegan2-cifar10-32": dict(family="stylegan2", res=32, url=f"{_SG2}/stylegan2-cifar10-32x32.pkl",
                                 native=True, notes="Class-conditional CIFAR-10."),
    # ---- R3GAN (native) ----------------------------------------------------------------
    "r3gan-ffhq-64": dict(family="r3gan", res=64, url=f"{_R3}/R3GAN-FFHQ-64x64/resolve/main/network-snapshot-final.pkl",
                          native=True, notes="Modern baseline, FFHQ 64."),
    "r3gan-ffhq-256": dict(family="r3gan", res=256,
                           url=f"{_R3}/R3GAN-FFHQ-256x256/resolve/main/network-snapshot-final.pkl", native=True,
                           notes="Modern baseline, FFHQ 256."),
    "r3gan-cifar10": dict(family="r3gan", res=32, url=f"{_R3}/R3GAN-CIFAR10/resolve/main/network-snapshot-final.pkl",
                          native=True, notes="Class-conditional CIFAR-10."),
    # ---- StyleGAN3 (official repo only, for now) ---------------------------------------
    "stylegan3-t-ffhqu-256": dict(family="stylegan3", res=256, url=f"{_SG3}/stylegan3-t-ffhqu-256x256.pkl",
                                  native=False, notes="Alias-free (translation equiv.)."),
    "stylegan3-r-ffhqu-256": dict(family="stylegan3", res=256, url=f"{_SG3}/stylegan3-r-ffhqu-256x256.pkl",
                                  native=False, notes="Alias-free (rotation equiv.)."),
    "stylegan3-t-afhqv2-512": dict(family="stylegan3", res=512, url=f"{_SG3}/stylegan3-t-afhqv2-512x512.pkl",
                                   native=False, notes=""),
    "stylegan3-r-afhqv2-512": dict(family="stylegan3", res=512, url=f"{_SG3}/stylegan3-r-afhqv2-512x512.pkl",
                                   native=False, notes=""),
    "stylegan3-t-ffhq-1024": dict(family="stylegan3", res=1024, url=f"{_SG3}/stylegan3-t-ffhq-1024x1024.pkl",
                                  native=False, notes=""),
    "stylegan3-r-metfacesu-1024": dict(family="stylegan3", res=1024,
                                       url=f"{_SG3}/stylegan3-r-metfacesu-1024x1024.pkl", native=False, notes=""),
    # ---- StyleGAN-XL / Projected GAN (official repo only) ------------------------------
    "stylegan-xl-ffhq-256": dict(family="stylegan-xl", res=256, url=f"{_XL}/ffhq256.pkl", native=False,
                                 notes="Projected discriminators + classifier guidance."),
    "stylegan-xl-imagenet-256": dict(family="stylegan-xl", res=256, url=f"{_XL}/imagenet256.pkl", native=False,
                                     notes="Class-conditional ImageNet."),
    "stylegan-xl-pokemon-256": dict(family="stylegan-xl", res=256, url=f"{_XL}/pokemon256.pkl", native=False,
                                    notes="Small-data domain."),
    "projected-gan-pokemon": dict(family="projected-gan", res=256, url=f"{_PG}/pokemon.pkl", native=False,
                                  notes="FastGAN generator + projected D. Converges very fast."),
    "projected-gan-art-painting": dict(family="projected-gan", res=256, url=f"{_PG}/art_painting.pkl",
                                       native=False, notes=""),
}


def list_models(family=None, native_only=False):
    rows = []
    for name, m in CATALOG.items():
        if family and m["family"] != family:
            continue
        if native_only and not m["native"]:
            continue
        rows.append((name, m))
    return rows


def local_path(name: str, root: str = "checkpoints") -> str:
    return os.path.join(root, f"{name}.pkl")


def download(name: str, root: str = "checkpoints") -> str:
    if os.path.exists(name):  # already a path
        return name
    if name not in CATALOG:
        if any(ch in name for ch in "/\\") or name.endswith((".pkl", ".pt")):
            raise FileNotFoundError(f"checkpoint not found: {name}")
        raise KeyError(f"'{name}' not in zoo. Run `python -m ganplay zoo` to list models.")
    path = local_path(name, root)
    if os.path.exists(path):
        return path
    os.makedirs(root, exist_ok=True)
    url = CATALOG[name]["url"]
    tmp = path + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=name) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    os.replace(tmp, path)
    return path


def resolve(name_or_path: str) -> str:
    """Accept a local checkpoint path or a zoo name (downloaded on demand)."""
    if os.path.exists(name_or_path):
        return name_or_path
    return download(name_or_path)
