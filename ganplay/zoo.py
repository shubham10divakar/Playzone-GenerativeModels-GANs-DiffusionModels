"""Catalog of pretrained GAN + diffusion checkpoints (all URLs verified reachable on 2026-12-06).

native=True   -> loads into ganplay's pure-PyTorch models: sample / inspect / fine-tune here.
native=False  -> only runs with the official repo (third_party/), which needs its CUDA ops.
sample=...    -> default sampling settings (e.g. EDM2 autoguidance: guiding net + strength).
"""
from __future__ import annotations

import os
import urllib.parse
import urllib.request

from tqdm import tqdm

_SG2 = "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files"
_SG3 = "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files"
_XL = "https://s3.eu-central-1.amazonaws.com/avg-projects/stylegan_xl/models"
_PG = "https://s3.eu-central-1.amazonaws.com/avg-projects/projected_gan/models"
_R3 = "https://huggingface.co/brownvc"
_EDM2 = "https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions"
_DIT = "https://dl.fbaipublicfiles.com/DiT/models"
_HF = "https://huggingface.co/stabilityai"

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
    # ---- GAT: Generative Adversarial Transformers (native) -------------------------------
    "gat-xl-2-256": dict(family="gat", res=256, ext=".pt",
                         url="https://drive.usercontent.google.com/download?id=1eMDfFlhFB_doTIJuLLZ9qpS1NknD0Ss2"
                             "&export=download&confirm=t", native=True,
                         notes="GAT-XL/2 ImageNet-256 (G+D+EMA+optim, 15.3 GB). One-step FID 2.18 (official)."),
    # ---- EDM2 diffusion (native) -------------------------------------------------------
    # img64 = pixel-space ImageNet 64x64; img512 = SD-VAE latent ImageNet 512x512. 1000 classes.
    # Name suffix: FID-optimal post-hoc EMA unless noted. "-guide" nets are the small guiding models.
    "edm2-img64-xs-guide": dict(family="edm2", res=64, url=f"{_EDM2}/edm2-img64-xs-0134217-0.110.pkl", native=True,
                                notes="125M guiding net for edm2-img64-s-autog (250 MB)."),
    "edm2-img64-s-autog": dict(family="edm2", res=64, url=f"{_EDM2}/edm2-img64-s-1073741-0.045.pkl", native=True,
                               sample=dict(gnet="edm2-img64-xs-guide", guidance=1.7),
                               notes="ImageNet-64, autoguidance FID 1.01. Best small start (560 MB)."),
    "edm2-img64-s": dict(family="edm2", res=64, url=f"{_EDM2}/edm2-img64-s-1073741-0.075.pkl", native=True,
                         notes="ImageNet-64 S, no guidance FID 1.58 (560 MB)."),
    "edm2-img64-m": dict(family="edm2", res=64, url=f"{_EDM2}/edm2-img64-m-2147483-0.060.pkl", native=True,
                         notes="ImageNet-64 M, FID 1.43 (1.0 GB)."),
    "edm2-img64-l": dict(family="edm2", res=64, url=f"{_EDM2}/edm2-img64-l-1073741-0.040.pkl", native=True,
                         notes="ImageNet-64 L, FID 1.33."),
    "edm2-img64-xl": dict(family="edm2", res=64, url=f"{_EDM2}/edm2-img64-xl-0671088-0.040.pkl", native=True,
                          notes="ImageNet-64 XL, FID 1.33 (2.2 GB)."),
    "edm2-img512-xs": dict(family="edm2", res=512, url=f"{_EDM2}/edm2-img512-xs-2147483-0.135.pkl", native=True,
                           notes="ImageNet-512 latent XS, FID 3.53 (250 MB + VAE)."),
    "edm2-img512-xs-guide": dict(family="edm2", res=512, url=f"{_EDM2}/edm2-img512-xs-0134217-0.125.pkl",
                                 native=True, notes="Guiding net for edm2-img512-s-autog."),
    "edm2-img512-s-autog": dict(family="edm2", res=512, url=f"{_EDM2}/edm2-img512-s-2147483-0.070.pkl", native=True,
                                sample=dict(gnet="edm2-img512-xs-guide", guidance=2.1),
                                notes="ImageNet-512 S, autoguidance FID 1.34."),
    "edm2-img512-s": dict(family="edm2", res=512, url=f"{_EDM2}/edm2-img512-s-2147483-0.130.pkl", native=True,
                          notes="ImageNet-512 S, FID 2.56."),
    "edm2-img512-m": dict(family="edm2", res=512, url=f"{_EDM2}/edm2-img512-m-2147483-0.100.pkl", native=True,
                          notes="ImageNet-512 M, FID 2.25."),
    "edm2-img512-xxl-autog": dict(family="edm2", res=512, url=f"{_EDM2}/edm2-img512-xxl-0939524-0.075.pkl",
                                  native=True, sample=dict(gnet="edm2-img512-m-guide", guidance=2.05),
                                  notes="ImageNet-512 XXL (1.5B), autoguidance FID 1.25 (3 GB)."),
    "edm2-img512-m-guide": dict(family="edm2", res=512, url=f"{_EDM2}/edm2-img512-m-0268435-0.155.pkl", native=True,
                                notes="Guiding net for edm2-img512-xxl-autog."),
    # ---- DiT / SiT diffusion transformers (native) -------------------------------------
    "dit-xl-256": dict(family="dit", res=256, url=f"{_DIT}/DiT-XL-2-256x256.pt", native=True,
                       notes="DiT-XL/2 ImageNet-256 (675M), FID 2.27 w/ CFG 1.5 (2.7 GB)."),
    "dit-xl-512": dict(family="dit", res=512, url=f"{_DIT}/DiT-XL-2-512x512.pt", native=True,
                       notes="DiT-XL/2 ImageNet-512, FID 3.04 (2.7 GB)."),
    "sit-xl-256": dict(family="sit", res=256, ext=".pt",
                       url="https://www.dl.dropboxusercontent.com/scl/fi/as9oeomcbub47de5g4be0/SiT-XL-2-256.pt"
                           "?rlkey=uxzxmpicu46coq3msb17b9ofa&dl=0", native=True,
                       notes="SiT-XL/2 flow-matching transformer, ImageNet-256, FID 2.06 (2.7 GB)."),
    # ---- VAEs used by latent models -----------------------------------------------------
    "sd-vae-ft-mse": dict(family="vae", res=0, url=f"{_HF}/sd-vae-ft-mse/resolve/main/diffusion_pytorch_model.safetensors",
                          native=True, notes="Stable Diffusion VAE (f8, 4ch). Used by EDM2-img512, DiT, SiT."),
    "sd-vae-ft-ema": dict(family="vae", res=0, url=f"{_HF}/sd-vae-ft-ema/resolve/main/diffusion_pytorch_model.safetensors",
                          native=True, notes="SD VAE, EMA-finetuned variant."),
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
    m = CATALOG.get(name, {})
    ext = m.get("ext") or os.path.splitext(urllib.parse.urlparse(m.get("url", "")).path)[1] or ".pkl"
    return os.path.join(root, f"{name}{ext}")


def family_of(name_or_path: str):
    """Zoo family for a zoo name or a path to a downloaded zoo file (else None)."""
    stem = os.path.splitext(os.path.basename(name_or_path))[0]
    m = CATALOG.get(name_or_path) or CATALOG.get(stem)
    return m["family"] if m else None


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
