"""Generation utilities: grids, latent interpolation videos, truncation sweeps, style mixing."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .utils import make_grid, save_grid, to_uint8


def _gen(G, family, z, c, psi=1.0, noise_mode="const"):
    if family == "stylegan2":
        return G(z, c, truncation_psi=psi, noise_mode=noise_mode)
    if family == "gat":
        return G(z, c, truncation_psi=psi)
    return G(z, c)


def _labels(G, n, class_idx, device):
    c = torch.zeros([n, G.c_dim], device=device)
    if G.c_dim:
        idx = torch.full([n], class_idx, device=device) if class_idx is not None else \
            torch.randint(G.c_dim, [n], device=device)
        c[torch.arange(n), idx] = 1
    return c


def _z(G, seeds, device):
    return torch.from_numpy(np.stack([np.random.RandomState(s).randn(G.z_dim) for s in seeds])).float().to(device)


@torch.no_grad()
def grid(G, family, out, seeds=range(16), psi=1.0, class_idx=None, device="cuda", nrow=None):
    seeds = list(seeds)
    imgs = []
    for i in range(0, len(seeds), 8):
        z = _z(G, seeds[i:i + 8], device)
        imgs.append(_gen(G, family, z, _labels(G, len(z), class_idx, device), psi))
    save_grid(torch.cat(imgs), out, nrow)
    return out


def _slerp(a, b, t):
    a_n, b_n = a / a.norm(dim=-1, keepdim=True), b / b.norm(dim=-1, keepdim=True)
    omega = torch.acos((a_n * b_n).sum(-1, keepdim=True).clamp(-1, 1))
    so = torch.sin(omega)
    return torch.where(so.abs() < 1e-6, (1 - t) * a + t * b,
                       torch.sin((1 - t) * omega) / so * a + torch.sin(t * omega) / so * b)


@torch.no_grad()
def interpolation(G, family, out, seeds=(0, 1, 2, 3), steps=30, psi=1.0, class_idx=None, device="cuda", fps=24,
                  space="w"):
    """Loop through seeds; writes an animated GIF. space='w' interpolates in W (stylegan2), else slerp in Z."""
    seeds = list(seeds) + [seeds[0]]
    zs = _z(G, seeds, device)
    c = _labels(G, 1, class_idx if class_idx is not None else 0, device)
    frames = []
    use_w = space == "w" and family == "stylegan2"
    if use_w:
        ws = G.mapping(zs, c.repeat(len(zs), 1), truncation_psi=psi)
    for k in range(len(seeds) - 1):
        for t in torch.linspace(0, 1, steps + 1)[:-1]:
            if use_w:
                w = ws[k:k + 1].lerp(ws[k + 1:k + 2], float(t))
                img = G.synthesis(w, noise_mode="const")
            else:
                z = _slerp(zs[k:k + 1], zs[k + 1:k + 2], float(t))
                img = _gen(G, family, z, c, psi)
            frames.append(Image.fromarray(to_uint8(img)[0]))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    return out


@torch.no_grad()
def truncation_sweep(G, family, out, seeds=range(6), psis=(1.0, 0.8, 0.6, 0.4, 0.2, 0.0), device="cuda"):
    """Rows = seeds, columns = truncation psi (stylegan2 only)."""
    assert family == "stylegan2", "truncation needs a mapping network (stylegan2)"
    seeds = list(seeds)
    z = _z(G, seeds, device)
    c = _labels(G, len(seeds), None, device)
    cols = [_gen(G, family, z, c, psi) for psi in psis]
    imgs = torch.stack(cols, dim=1).flatten(0, 1)
    save_grid(imgs, out, nrow=len(psis))
    return out


@torch.no_grad()
def style_mixing(G, family, out, row_seeds=range(4), col_seeds=range(10, 14), mix_layers=None, psi=0.7,
                 device="cuda"):
    """Classic StyleGAN figure: rows take coarse styles from row seeds, fine styles from column seeds."""
    assert family == "stylegan2", "style mixing needs a mapping network (stylegan2)"
    row_seeds, col_seeds = list(row_seeds), list(col_seeds)
    num_ws = G.num_ws
    mix_layers = list(mix_layers) if mix_layers is not None else list(range(num_ws // 2, num_ws))
    zr, zc = _z(G, row_seeds, device), _z(G, col_seeds, device)
    c = _labels(G, 1, None, device)
    wr = G.mapping(zr, c.repeat(len(zr), 1), truncation_psi=psi)
    wc = G.mapping(zc, c.repeat(len(zc), 1), truncation_psi=psi)
    blank = torch.ones([1, G.img_channels, G.img_resolution, G.img_resolution], device=device)
    tiles = [blank] + [G.synthesis(wc[j:j + 1], noise_mode="const") for j in range(len(col_seeds))]
    for i in range(len(row_seeds)):
        tiles.append(G.synthesis(wr[i:i + 1], noise_mode="const"))
        for j in range(len(col_seeds)):
            w = wr[i:i + 1].clone()
            w[:, mix_layers] = wc[j:j + 1, mix_layers]
            tiles.append(G.synthesis(w, noise_mode="const"))
    Image.fromarray(make_grid(torch.cat(tiles), nrow=len(col_seeds) + 1)).save(out)
    return out
