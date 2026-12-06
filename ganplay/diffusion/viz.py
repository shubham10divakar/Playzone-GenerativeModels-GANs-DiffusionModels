"""Diffusion visualizations: sample grids, class sweeps, guidance sweeps, and the denoising process."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from ..utils import make_grid, save_grid


@torch.no_grad()
def grid(m, out, seeds=range(16), class_idx=None, steps=None, guidance=None, gnet=None, method=None, nrow=None):
    img = m.sample(list(seeds), class_idx=class_idx, steps=steps, guidance=guidance, gnet=gnet, method=method)
    save_grid(img, out, nrow)
    return out


@torch.no_grad()
def class_sweep(m, out, classes, seeds=range(6), **kw):
    """Rows = classes, columns = seeds (same noise per column)."""
    rows = [m.sample(list(seeds), class_idx=c, **kw) for c in classes]
    save_grid(torch.cat(rows), out, nrow=len(list(seeds)))
    return out


@torch.no_grad()
def guidance_sweep(m, out, seeds=range(4), scales=(1.0, 1.5, 2.0, 3.0, 4.0, 6.0), class_idx=None, gnet=None, **kw):
    """Rows = seeds, columns = guidance strength (CFG for DiT/SiT, autoguidance for EDM2 with --gnet)."""
    cols = [m.sample(list(seeds), class_idx=class_idx, guidance=s, gnet=gnet, **kw) for s in scales]
    img = torch.stack(cols, dim=1).flatten(0, 1)
    save_grid(img, out, nrow=len(scales))
    return out


@torch.no_grad()
def process(m, out, seeds=range(4), class_idx=None, steps=None, frames=8, gif=True, **kw):
    """The reverse process: noise -> image. Writes a strip PNG (rows = seeds) and, optionally, a GIF."""
    seeds = list(seeds)
    snaps = []
    data_std = 0.5 if m.family == "edm2" else 1.0

    def cb(i, x):
        snaps.append(x.detach().float().clone())

    final = m.sample(seeds, class_idx=class_idx, steps=steps, batch=len(seeds), callback=cb, **kw)
    pick = np.unique(np.linspace(0, len(snaps) - 1, frames).round().astype(int))
    cols = []
    for k in pick:
        x = snaps[k]
        x = x / x.flatten(1).std(dim=1).clamp(min=1e-6).view(-1, 1, 1, 1) * data_std  # normalize noisy states
        cols.append(m.decode(x) if m.latent else x.clamp(-1, 1))
    cols[-1] = final
    strip = torch.stack(cols, dim=1).flatten(0, 1)
    save_grid(strip, out, nrow=len(cols))
    if gif:
        gif_path = out.rsplit(".", 1)[0] + ".gif"
        imgs = [Image.fromarray(make_grid(c, nrow=len(seeds))) for c in cols]
        imgs[0].save(gif_path, save_all=True, append_images=imgs[1:] + [imgs[-1]] * 3, duration=250, loop=0)
    return out
