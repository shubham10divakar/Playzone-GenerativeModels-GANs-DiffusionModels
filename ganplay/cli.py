"""`python -m ganplay <command>` - the playground's single entry point.

  zoo        list pretrained checkpoints        inspect    architecture / freeze handles
  download   fetch checkpoints                  sample     grids, interpolation GIFs, truncation, style mixing
  prepare    images folder -> training zip      train      train from scratch or fine-tune (YAML + overrides)
  convert    NVIDIA/R3GAN .pkl -> native .pt    fid        FID of a checkpoint vs a dataset
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml


def _seeds(s: str):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def _device(name):
    import torch
    return name if (name != "cuda" or torch.cuda.is_available()) else "cpu"


def _set(cfg: dict, dotted: str, value):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


# ---------------------------------------------------------------------------- commands

def cmd_zoo(a):
    from .models import FAMILIES
    from .zoo import list_models, local_path
    print("\nNative families (pure PyTorch, trainable here):")
    for name, f in FAMILIES.items():
        print(f"  {name:10s} {f['paper']}")
    print(f"\n{'name':30s} {'family':14s} {'res':>5s}  native  local  notes")
    for name, m in list_models(a.family, a.native):
        local = "yes" if os.path.exists(local_path(name)) else "-"
        print(f"{name:30s} {m['family']:14s} {m['res']:5d}  {'yes' if m['native'] else 'no':6s}  {local:5s}  {m['notes']}")


def cmd_download(a):
    from .zoo import download
    for n in a.names:
        print(download(n))


def cmd_prepare(a):
    from .data.prepare import prepare
    prepare(a.src, a.dest, a.res, mode=a.mode, labels=a.labels, max_images=a.max_images, channels=a.channels)


def cmd_train(a):
    from .training.trainer import train
    cfg = {}
    if a.config:
        with open(a.config) as f:
            cfg = yaml.safe_load(f) or {}
    for ov in a.overrides:
        if "=" not in ov:
            sys.exit(f"override must look like key=value, got '{ov}'")
        k, v = ov.split("=", 1)
        _set(cfg, k, yaml.safe_load(v))
    if cfg.get("resume"):
        from .zoo import resolve
        cfg["resume"] = resolve(cfg["resume"])
    train(cfg)


def _load(ckpt, device):
    from .checkpoint import load
    from .zoo import resolve
    return load(resolve(ckpt), device=device)


def cmd_sample(a):
    from . import sample
    dev = _device(a.device)
    L = _load(a.ckpt, dev)
    G = L.G_ema.eval()
    seeds = _seeds(a.seeds)
    out = a.out or f"{os.path.splitext(os.path.basename(a.ckpt))[0]}-{a.mode}.{'gif' if a.mode == 'interp' else 'png'}"
    if a.mode == "grid":
        sample.grid(G, L.family, out, seeds, a.psi, a.class_idx, dev)
    elif a.mode == "interp":
        sample.interpolation(G, L.family, out, seeds, a.steps, a.psi, a.class_idx, dev)
    elif a.mode == "trunc":
        sample.truncation_sweep(G, L.family, out, seeds[:6], device=dev)
    elif a.mode == "mix":
        sample.style_mixing(G, L.family, out, seeds[:4], [s + 100 for s in seeds[:6]], psi=a.psi, device=dev)
    print(f"wrote {out}")


def cmd_inspect(a):
    from .explore import describe
    from .models import build, preset
    if a.ckpt:
        L = _load(a.ckpt, "cpu")
        family, G, D = L.family, L.G_ema, L.D
        print(f"checkpoint: {L.source}\nfamily: {family}\nG_kwargs: {L.G_kwargs}")
        if a.dump_source and L.module_src:
            os.makedirs(a.dump_source, exist_ok=True)
            for k, src in L.module_src.items():
                p = os.path.join(a.dump_source, f"{k}_source.py")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(src)
                print(f"embedded source of {k} -> {p}")
    else:
        if not (a.family and a.res):
            sys.exit("give a checkpoint, or --family and --res")
        family = a.family
        G_kwargs, D_kwargs = preset(family, a.res, a.preset)
        G, D = build(family, G_kwargs, D_kwargs)
        print(f"family: {family}  preset: {a.preset}\nG_kwargs: {G_kwargs}")
    print(describe(family, G, D, depth=a.depth))


def cmd_convert(a):
    from .checkpoint import load, save
    L = _load(a.pkl, "cpu")
    D = L.D
    if D is None:
        from .models import build, preset
        _, L.D_kwargs = preset(L.family, L.G_ema.img_resolution, c_dim=L.G_kwargs.get("c_dim", 0))
        _, D = build(L.family, L.G_kwargs, L.D_kwargs)
    save(a.out, L.family, L.G, D, L.G_ema, L.G_kwargs, L.D_kwargs, cur_nimg=0, extra=dict(source=L.source))
    print(f"{L.family} -> {a.out}")


def cmd_fid(a):
    from .data import ImageDataset
    from .metrics.fid import compute_fid
    dev = _device(a.device)
    L = _load(a.ckpt, dev)
    ds = ImageDataset(a.data, resolution=L.G_ema.img_resolution, use_labels=bool(L.G_ema.c_dim))
    fid = compute_fid(L.G_ema, L.family, ds, num_gen=a.num, max_real=a.max_real, device=dev)
    print(f"FID ({a.num // 1000}k gen vs {min(a.max_real or 10 ** 9, len(ds.files))} real) = {fid:.2f}")


# ---------------------------------------------------------------------------- parser

def main(argv=None):
    p = argparse.ArgumentParser(prog="ganplay", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("zoo", help="list pretrained checkpoints")
    s.add_argument("--family")
    s.add_argument("--native", action="store_true", help="only checkpoints loadable natively")
    s.set_defaults(fn=cmd_zoo)

    s = sub.add_parser("download", help="download zoo checkpoints into checkpoints/")
    s.add_argument("names", nargs="+")
    s.set_defaults(fn=cmd_download)

    s = sub.add_parser("prepare", help="image folder -> training zip")
    s.add_argument("src")
    s.add_argument("dest")
    s.add_argument("--res", type=int, required=True)
    s.add_argument("--mode", default="center-crop", choices=["center-crop", "pad", "stretch"])
    s.add_argument("--labels", default="none", choices=["none", "subdirs"])
    s.add_argument("--max-images", type=int)
    s.add_argument("--channels", type=int, default=3, choices=[1, 3])
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("train", help="train / fine-tune: train --config cfg.yaml key=value ...")
    s.add_argument("--config")
    s.add_argument("overrides", nargs="*", help="dotted overrides, e.g. batch=8 transfer.freeze_d=4")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("sample", help="generate images from a checkpoint (path or zoo name)")
    s.add_argument("ckpt")
    s.add_argument("--mode", default="grid", choices=["grid", "interp", "trunc", "mix"])
    s.add_argument("--seeds", default="0-15")
    s.add_argument("--psi", type=float, default=1.0, help="truncation (stylegan2)")
    s.add_argument("--class-idx", type=int)
    s.add_argument("--steps", type=int, default=30, help="frames between seeds (interp)")
    s.add_argument("--out")
    s.add_argument("--device", default="cuda")
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("inspect", help="layer-by-layer architecture summary")
    s.add_argument("ckpt", nargs="?")
    s.add_argument("--family")
    s.add_argument("--res", type=int)
    s.add_argument("--preset", default="auto")
    s.add_argument("--depth", type=int, default=2)
    s.add_argument("--dump-source", metavar="DIR", help="write source code embedded in an NVIDIA pickle")
    s.set_defaults(fn=cmd_inspect)

    s = sub.add_parser("convert", help="official .pkl -> native .pt")
    s.add_argument("pkl")
    s.add_argument("out")
    s.set_defaults(fn=cmd_convert)

    s = sub.add_parser("fid", help="FID of a checkpoint against a dataset")
    s.add_argument("ckpt")
    s.add_argument("--data", required=True)
    s.add_argument("--num", type=int, default=10000)
    s.add_argument("--max-real", type=int)
    s.add_argument("--device", default="cuda")
    s.set_defaults(fn=cmd_fid)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
