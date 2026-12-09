"""Fréchet Inception Distance with the same Inception weights as the StyleGAN papers.

Dataset statistics are cached under checkpoints/fid_stats/. Numbers are comparable to
the official `fid50k_full` only when using all real images and num_gen=50000.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request

import numpy as np
import scipy.linalg
import torch
from tqdm import tqdm

from .. import legacy
from .inception import InceptionV3

INCEPTION_URL = "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl"
CACHE_DIR = os.environ.get("GANPLAY_CACHE", "checkpoints")
_detector = {}


def get_inception(device) -> InceptionV3:
    key = str(device)
    if key not in _detector:
        path = os.path.join(CACHE_DIR, "inception-2015-12-05.pkl")
        if not os.path.exists(path):
            os.makedirs(CACHE_DIR, exist_ok=True)
            print(f"Downloading Inception weights -> {path}")
            urllib.request.urlretrieve(INCEPTION_URL, path)
        with open(path, "rb") as f:
            info = legacy._net_info(legacy._Unpickler(f).load())
        net = InceptionV3()
        sd = {k: v for k, v in info.state_dict.items()}
        net.load_state_dict(sd, strict=True)
        _detector[key] = net.eval().requires_grad_(False).to(device)
    return _detector[key]


def _stats(feats: np.ndarray):
    return feats.mean(0), np.cov(feats, rowvar=False)


def frechet_distance(mu1, s1, mu2, s2) -> float:
    m = np.square(mu1 - mu2).sum()
    covmean, _ = scipy.linalg.sqrtm(np.dot(s1, s2), disp=False)
    return float(np.real(m + np.trace(s1 + s2 - covmean * 2)))


@torch.no_grad()
def dataset_stats(dataset, max_items=None, batch=64, device="cuda"):
    n = len(dataset.files) if max_items is None else min(max_items, len(dataset.files))
    key = hashlib.md5(f"{os.path.abspath(dataset.path)}-{dataset.resolution}-{n}".encode()).hexdigest()[:12]
    cache = os.path.join(CACHE_DIR, "fid_stats", f"{os.path.basename(dataset.path)}-{key}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["mu"], d["sigma"]
    det = get_inception(device)
    sub = torch.utils.data.Subset(dataset, range(n))  # no x-flips: first n indices are originals
    loader = torch.utils.data.DataLoader(sub, batch_size=batch, num_workers=0)
    feats = []
    for img, _ in tqdm(loader, desc="FID real stats", leave=False):
        if img.shape[1] == 1:
            img = img.repeat(1, 3, 1, 1)
        feats.append(det(img.to(device)).cpu().numpy())
    mu, sigma = _stats(np.concatenate(feats))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, mu=mu, sigma=sigma)
    return mu, sigma


@torch.no_grad()
def generator_stats(G, family, num_gen=10000, batch=32, device="cuda", labels=None, truncation_psi=1.0):
    det = get_inception(device)
    feats = []
    G = G.eval()
    for i in tqdm(range(0, num_gen, batch), desc="FID fake stats", leave=False):
        b = min(batch, num_gen - i)
        z = torch.randn([b, G.z_dim], device=device)
        if G.c_dim and labels is not None:
            c = torch.from_numpy(labels[np.random.randint(len(labels), size=b)]).to(device)
        else:
            c = torch.zeros([b, G.c_dim], device=device)
        kw = dict(truncation_psi=truncation_psi, noise_mode="random") if family == "stylegan2" else \
            dict(truncation_psi=truncation_psi) if family == "gat" else {}
        img = G(z, c, **kw)
        img = (img * 127.5 + 128).clamp(0, 255).to(torch.uint8)
        if img.shape[1] == 1:
            img = img.repeat(1, 3, 1, 1)
        feats.append(det(img).cpu().numpy())
    return _stats(np.concatenate(feats))


def compute_fid(G, family, dataset, num_gen=10000, max_real=None, device="cuda"):
    mu_r, s_r = dataset_stats(dataset, max_items=max_real, device=device)
    mu_g, s_g = generator_stats(G, family, num_gen=num_gen, device=device, labels=dataset.labels)
    return frechet_distance(mu_r, s_r, mu_g, s_g)


@torch.no_grad()
def sampler_stats(gen_fn, num_gen=10000, batch=16, device="cuda"):
    """gen_fn(list_of_seeds) -> images in [-1, 1]. Used for diffusion models (seeded, reproducible)."""
    det = get_inception(device)
    feats = []
    for i in tqdm(range(0, num_gen, batch), desc="FID fake stats", leave=False):
        img = gen_fn(list(range(i, min(i + batch, num_gen))))
        img = (img * 127.5 + 128).clamp(0, 255).to(torch.uint8)
        if img.shape[1] == 1:
            img = img.repeat(1, 3, 1, 1)
        feats.append(det(img.to(device)).cpu().numpy())
    return _stats(np.concatenate(feats))


def compute_fid_fn(gen_fn, dataset, num_gen=10000, max_real=None, device="cuda", batch=16):
    mu_r, s_r = dataset_stats(dataset, max_items=max_real, device=device)
    mu_g, s_g = sampler_stats(gen_fn, num_gen=num_gen, batch=batch, device=device)
    return frechet_distance(mu_r, s_r, mu_g, s_g)
