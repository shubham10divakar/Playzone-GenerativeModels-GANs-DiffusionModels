"""Architecture explorer: per-layer output shapes, parameter counts, and freeze-able blocks."""
from __future__ import annotations

import torch
import torch.nn as nn

from .training.transfer import g_blocks


def _fmt(n):
    return f"{n / 1e6:.2f}M" if n >= 1e5 else f"{n / 1e3:.1f}K" if n >= 1e3 else str(n)


def _shape(o):
    if isinstance(o, torch.Tensor):
        return "x".join(str(s) for s in o.shape)
    if isinstance(o, (tuple, list)):
        return ", ".join(_shape(x) for x in o if x is not None)
    return ""


@torch.no_grad()
def layer_table(module: nn.Module, run, max_depth=3):
    """Run `run()` once and record output shapes of every submodule up to `max_depth`."""
    rows, hooks = [], []
    mods = dict(module.named_modules())
    order = {name: i for i, name in enumerate(mods)}
    for name, m in mods.items():
        if not name or isinstance(m, (nn.ModuleList, nn.ModuleDict)):
            continue  # containers are never called; show their children instead
        parts = name.split(".")
        depth = sum(1 for i in range(1, len(parts) + 1)
                    if not isinstance(mods[".".join(parts[:i])], (nn.ModuleList, nn.ModuleDict)))
        if depth > max_depth:
            continue
        params = sum(p.numel() for p in m.parameters())

        def hook(_m, _i, o, name=name, depth=depth, params=params, typ=type(m).__name__):
            rows.append((name, depth, typ, _shape(o), params))
        hooks.append(m.register_forward_hook(hook))
    try:
        run()
    finally:
        for h in hooks:
            h.remove()
    seen, out = set(), []
    for r in rows:  # keep first call of each module
        if r[0] not in seen:
            seen.add(r[0])
            out.append(r)
    return sorted(out, key=lambda r: order[r[0]])  # definition order (parents before children)


def describe(family, G, D, depth=2, device="cpu"):
    G, D = G.to(device).eval(), D.to(device).eval() if D is not None else None
    z = torch.randn([2, G.z_dim], device=device)
    c = torch.zeros([2, G.c_dim], device=device)
    if G.c_dim:
        c[:, 0] = 1
    lines = []
    if family == "gat":  # latent-space G (SD-VAE 4ch grid) and an MNG-stack D
        c = torch.zeros([2], dtype=torch.long, device=device)
    g_rows = layer_table(G, lambda: G(z, c), depth)
    lines.append(f"\n=== Generator ({family})  {_fmt(sum(p.numel() for p in G.parameters()))} params ===")
    lines.append(f"{'module':52s} {'type':24s} {'output':22s} {'params':>9s}")
    for name, d, typ, shp, n in g_rows:
        lines.append(f"{'  ' * (d - 1) + name:52s} {typ:24s} {shp:22s} {_fmt(n):>9s}")
    if D is not None:
        img = torch.zeros([2, G.img_channels, G.img_resolution, G.img_resolution], device=device)
        if family == "gat":
            img = torch.zeros([D.num_scales, 2, D.in_channels, D.input_size, D.input_size], device=device)
        d_rows = layer_table(D, lambda: D(img, c), depth)
        lines.append(f"\n=== Discriminator  {_fmt(sum(p.numel() for p in D.parameters()))} params ===")
        lines.append(f"{'module':52s} {'type':24s} {'output':22s} {'params':>9s}")
        for name, d, typ, shp, n in d_rows:
            lines.append(f"{'  ' * (d - 1) + name:52s} {typ:24s} {shp:22s} {_fmt(n):>9s}")

    lines.append("\n=== Transfer-learning handles ===")
    lines.append("G blocks (coarse -> fine)   -> transfer.freeze_g_blocks=N freezes the first N:")
    for i, b in enumerate(g_blocks(family, G)):
        lines.append(f"   {i + 1:2d}. {b:28s} {_fmt(sum(p.numel() for p in G.get_submodule(b).parameters()))}")
    if D is not None:
        lines.append("D blocks (input -> output)  -> transfer.freeze_d=N freezes the first N (FreezeD):")
        for i, b in enumerate(D.blocks_input_to_output()):
            lines.append(f"   {i + 1:2d}. {b:28s} {_fmt(sum(p.numel() for p in D.get_submodule(b).parameters()))}")
    return "\n".join(lines)


def describe_diffusion(m, depth=2, device="cpu"):
    """Layer table + transfer-mode summary for a ganplay.diffusion.DiffusionModel."""
    from .diffusion.trainer import select_trainable
    net = m.ema.to(device).float().eval()
    if hasattr(net, "precision"):
        net.precision = "fp32"
    x = torch.randn([2, m.net_channels, m.net_resolution, m.net_resolution], device=device)
    if m.family == "edm2":
        labels = m.labels_for(2, 0, device=device)
        run = lambda: net(x, torch.ones([2], device=device), labels)  # noqa: E731
    else:
        y = torch.zeros([2], dtype=torch.long, device=device)
        run = lambda: net(x, torch.full([2], 500.0 if m.family == "dit" else 0.5, device=device), y)  # noqa: E731
    rows = layer_table(net, run, depth)
    space = f"latent {m.net_channels}x{m.net_resolution}^2 (SD-VAE f8)" if m.latent else "pixel"
    lines = [f"\n=== {m.family.upper()} denoiser  {_fmt(sum(p.numel() for p in net.parameters()))} params  "
             f"[{space}, image {m.img_resolution}px, classes {m.num_classes}] ===",
             f"{'module':52s} {'type':24s} {'output':22s} {'params':>9s}"]
    for name, d, typ, shp, n in rows:
        lines.append(f"{'  ' * (d - 1) + name:52s} {typ:24s} {shp:22s} {_fmt(n):>9s}")
    lines.append("\n=== Transfer-learning handles (transfer.mode=...) ===")
    import copy as _copy
    probe = _copy.deepcopy(net)
    for mode in ("full", "cond", "bias", "last"):
        n_train, n_total = select_trainable(m.family, probe, mode, last_n=4)
        lines.append(f"   {mode:5s} trains {_fmt(n_train):>8s} / {_fmt(n_total)}  ({100 * n_train / n_total:.1f}%)")
    lines.append("   (last = last 4 transformer blocks / decoder blocks; set transfer.last_n)")
    return "\n".join(lines)
