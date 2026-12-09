"""`python -m ganplay <command>` - the playground's single entry point (GANs + diffusion models).

  zoo        list pretrained checkpoints        inspect    architecture / freeze handles
  download   fetch checkpoints                  sample     GAN: grid/interp/trunc/mix  diffusion: grid/process/classes/guidance
  prepare    images folder -> training zip      train      train from scratch or fine-tune (YAML + overrides)
  split      stratified train/val/test JSON     encode     image zip -> SD-VAE latents (for GAT)
  convert    official checkpoint -> native .pt  fid        FID of a checkpoint vs a dataset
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


DIFFUSION = ("edm2", "dit", "sit")


def _diffusion_path(ckpt):
    """(resolved_path, family) if `ckpt` is a diffusion checkpoint, else (resolved_path, None)."""
    from .diffusion import is_diffusion_checkpoint
    from .zoo import family_of, resolve
    fam = family_of(ckpt)
    if fam == "vae":
        sys.exit(f"{ckpt} is a VAE, not a generative model")
    path = resolve(ckpt)
    if fam in DIFFUSION:
        return path, fam
    if is_diffusion_checkpoint(path, fam if fam else None):
        return path, "auto"
    return path, None


def _load_diffusion(path, fam, device, inference=True):
    import torch
    from .diffusion import load
    hint = fam if fam in DIFFUSION else None
    dtype = torch.bfloat16 if inference and device.startswith("cuda") and \
        (hint in ("dit", "sit") or path.endswith(".pt")) else None
    return load(path, device=device, family_hint=hint, with_net=not inference, dtype=dtype)


def _set(cfg: dict, dotted: str, value):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


# ---------------------------------------------------------------------------- commands

def cmd_zoo(a):
    from .diffusion import FAMILIES as DFAM
    from .models import FAMILIES
    from .zoo import list_models, local_path
    print("\nNative GAN families (pure PyTorch, trainable here):")
    for name, f in FAMILIES.items():
        print(f"  {name:10s} {f['paper']}")
    print("Native diffusion families:")
    for name, f in DFAM.items():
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
    prepare(a.src, a.dest, a.res, mode=a.mode, labels=a.labels, max_images=a.max_images, channels=a.channels,
            split_file=a.split_file, split=a.split)


def cmd_encode(a):
    from .data.latents import encode_dataset
    encode_dataset(a.src, a.dest, vae=a.vae, resolution=a.res, xflip=not a.no_xflip, batch=a.batch,
                   device=_device(a.device))


def cmd_split(a):
    from .data.split import make_split
    ratios = [float(x) for x in a.ratios.split(",")]
    names = a.names.split(",")
    make_split(a.src, a.dest, ratios=ratios, names=names, seed=a.seed)


def _is_gat(path_or_name) -> bool:
    from .zoo import family_of
    if family_of(path_or_name) == "gat":
        return True
    if isinstance(path_or_name, str) and path_or_name.endswith(".pt") and os.path.exists(path_or_name):
        import torch
        from .models.gat import is_official
        try:
            ck = torch.load(path_or_name, map_location="meta", weights_only=True, mmap=True)
        except Exception:
            return False
        return isinstance(ck, dict) and (ck.get("family") == "gat" or is_official(ck))
    return False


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
    if cfg.get("resume") == "auto":  # newest latest.pt of a run with this config's name
        from .training.runlog import find_latest
        cfg["resume"] = find_latest(cfg.get("run_dir", "runs"), cfg.get("name"))
    if cfg.get("family") == "gat" or (cfg.get("resume") and _is_gat(cfg["resume"])):
        from .training.gat_trainer import train as gtrain
        if cfg.get("resume"):
            from .zoo import resolve
            cfg["resume"] = resolve(cfg["resume"])
        return gtrain(cfg)
    if cfg.get("resume"):
        from .zoo import family_of
        path, fam = _diffusion_path(cfg["resume"])
        if fam:
            from .diffusion.trainer import train as dtrain
            hint = fam if fam in DIFFUSION else family_of(cfg["resume"])
            cfg["resume"] = path
            if hint in DIFFUSION:
                cfg.setdefault("family", hint)
            return dtrain(cfg)
        cfg["resume"] = path
    elif cfg.get("family") in DIFFUSION:
        from .diffusion.trainer import train as dtrain
        return dtrain(cfg)
    train(cfg)


def _load(ckpt, device):
    from .checkpoint import load
    from .zoo import resolve
    return load(resolve(ckpt), device=device)


def _pixel_G(L, device):
    """Generator that outputs pixels: GAT decodes its latents with the SD-VAE."""
    if L.family != "gat":
        return L.G_ema.eval()
    import torch
    from .diffusion.vae import LatentCodec, load_vae
    from .models.gat import PixelGenerator
    from .zoo import resolve
    vae = (L.config or {}).get("vae", "sd-vae-ft-mse")
    dt = torch.float16 if str(device).startswith("cuda") else torch.float32
    codec = LatentCodec(load_vae(resolve(vae), device=device, dtype=dt), style="sd")
    G = L.G_ema.eval()
    return PixelGenerator(G, codec, dtype=torch.bfloat16 if str(device).startswith("cuda") else None)


def cmd_sample_diffusion(a, path, fam, dev):
    from .diffusion import viz
    from .zoo import CATALOG
    m = _load_diffusion(path, fam, dev)
    zoo_defaults = CATALOG.get(a.ckpt, {}).get("sample", {})
    gnet_name = a.gnet or (zoo_defaults.get("gnet") if a.guidance is None else None)
    guidance = a.guidance if a.guidance is not None else zoo_defaults.get("guidance")
    gnet = None
    if gnet_name and m.family == "edm2":
        gp, gf = _diffusion_path(gnet_name)
        gnet = _load_diffusion(gp, gf, dev)
        print(f"autoguidance: {gnet_name} (strength {guidance})")
    kw = dict(steps=a.num_steps, method=a.method)
    seeds = _seeds(a.seeds)
    stem = os.path.splitext(os.path.basename(path))[0]
    out = a.out or f"{stem}-{a.mode}.png"
    print(f"{m.family}: {m.img_resolution}px {'latent' if m.latent else 'pixel'}, {m.num_classes} classes")
    if a.mode == "grid":
        viz.grid(m, out, seeds, a.class_idx, guidance=guidance, gnet=gnet, **kw)
    elif a.mode == "process":
        viz.process(m, out, seeds[:4], a.class_idx, guidance=guidance, gnet=gnet, **kw)
    elif a.mode == "classes":
        classes = _seeds(a.classes) if a.classes else [207, 88, 279, 388, 417, 980]
        viz.class_sweep(m, out, classes, seeds[:6], guidance=guidance, gnet=gnet, **kw)
    elif a.mode == "guidance":
        scales = [float(x) for x in a.scales.split(",")]
        viz.guidance_sweep(m, out, seeds[:4], scales, a.class_idx, gnet=gnet, **kw)
    else:
        sys.exit(f"mode '{a.mode}' is GAN-only; diffusion modes: grid, process, classes, guidance")
    print(f"wrote {out}")


def cmd_sample(a):
    from . import sample
    dev = _device(a.device)
    path, fam = _diffusion_path(a.ckpt)
    if fam:
        return cmd_sample_diffusion(a, path, fam, dev)
    if a.mode not in ("grid", "interp", "trunc", "mix"):
        sys.exit(f"mode '{a.mode}' is for diffusion models")
    L = _load(path, dev)
    G = _pixel_G(L, dev)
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
        path, fam = _diffusion_path(a.ckpt)
        if fam:
            from .explore import describe_diffusion
            m = _load_diffusion(path, fam, "cpu")
            print(f"checkpoint: {path}\nfamily: {m.family}\nnet_kwargs: {m.net_kwargs}")
            src = m.extra.get("module_src")
            if a.dump_source and src:
                os.makedirs(a.dump_source, exist_ok=True)
                p = os.path.join(a.dump_source, "ema_source.py")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(src)
                print(f"embedded source -> {p}")
            print(describe_diffusion(m, depth=a.depth))
            return
        L = _load(path, "cpu")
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
        if family in DIFFUSION:
            from .diffusion import new_model
            from .diffusion import preset as dpreset
            from .explore import describe_diffusion
            kw, latent = dpreset(family, a.res, None if a.preset == "auto" else a.preset, num_classes=a.classes or 0)
            print(f"family: {family}  preset: {a.preset}\nnet_kwargs: {kw}")
            print(describe_diffusion(new_model(family, kw, latent), depth=a.depth))
            return
        G_kwargs, D_kwargs = preset(family, a.res, a.preset)
        G, D = build(family, G_kwargs, D_kwargs)
        print(f"family: {family}  preset: {a.preset}\nG_kwargs: {G_kwargs}")
    print(describe(family, G, D, depth=a.depth))


def cmd_convert(a):
    from .checkpoint import load, save
    path, fam = _diffusion_path(a.pkl)
    if fam:
        from .diffusion import save as dsave
        m = _load_diffusion(path, fam, "cpu", inference=False)
        dsave(a.out, m, extra=dict(source=path))
        print(f"{m.family} -> {a.out}")
        return
    L = _load(path, "cpu")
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
    path, fam = _diffusion_path(a.ckpt)
    if fam:
        from .metrics.fid import compute_fid_fn
        m = _load_diffusion(path, fam, dev)
        ds = ImageDataset(a.data, resolution=m.img_resolution, use_labels=False)
        fid = compute_fid_fn(lambda s: m.sample(s, steps=a.num_steps, guidance=a.guidance, batch=16), ds,
                             num_gen=a.num, max_real=a.max_real, device=dev)
        print(f"FID ({a.num // 1000}k gen vs {min(a.max_real or 10 ** 9, len(ds.files))} real) = {fid:.2f}")
        return
    L = _load(path, dev)
    ds = ImageDataset(a.data, resolution=L.G_ema.img_resolution, use_labels=bool(L.G_ema.c_dim))
    fid = compute_fid(_pixel_G(L, dev), L.family, ds, num_gen=a.num, max_real=a.max_real, device=dev)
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
    s.add_argument("--split-file", help="JSON from `ganplay split`: only pack the images of --split")
    s.add_argument("--split", default="train")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("split", help="stratified train/val/test split of a class-per-folder dataset (JSON)")
    s.add_argument("src")
    s.add_argument("dest")
    s.add_argument("--ratios", default="0.8,0.1,0.1")
    s.add_argument("--names", default="train,val,test")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_split)

    s = sub.add_parser("encode", help="image zip/folder -> SD-VAE latents .npy (training data for GAT)")
    s.add_argument("src")
    s.add_argument("dest")
    s.add_argument("--vae", default="sd-vae-ft-mse")
    s.add_argument("--res", type=int, help="resize to this resolution first (default: dataset resolution)")
    s.add_argument("--no-xflip", action="store_true", help="don't also store mirrored copies")
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--device", default="cuda")
    s.set_defaults(fn=cmd_encode)

    s = sub.add_parser("train", help="train / fine-tune: train --config cfg.yaml key=value ...")
    s.add_argument("--config")
    s.add_argument("overrides", nargs="*", help="dotted overrides, e.g. batch=8 transfer.freeze_d=4")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("sample", help="generate images from a checkpoint (path or zoo name)")
    s.add_argument("ckpt")
    s.add_argument("--mode", default="grid", choices=["grid", "interp", "trunc", "mix", "process", "classes", "guidance"],
                   help="GAN: grid/interp/trunc/mix ; diffusion: grid/process/classes/guidance")
    s.add_argument("--seeds", default="0-15")
    s.add_argument("--psi", type=float, default=1.0, help="truncation (stylegan2)")
    s.add_argument("--class-idx", type=int)
    s.add_argument("--steps", type=int, default=30, help="frames between seeds (interp)")
    s.add_argument("--num-steps", type=int, help="diffusion sampling steps (default: edm2 32, dit 250, sit 50)")
    s.add_argument("--guidance", type=float, help="diffusion guidance (CFG for dit/sit; autoguidance for edm2)")
    s.add_argument("--gnet", help="edm2 guiding network (zoo name or path); zoo '-autog' models set it")
    s.add_argument("--method", help="dit: ddpm|ddim ; sit: heun|euler")
    s.add_argument("--classes", help="class list for --mode classes, e.g. 207,88,279")
    s.add_argument("--scales", default="1,1.5,2,3,4,6", help="guidance values for --mode guidance")
    s.add_argument("--out")
    s.add_argument("--device", default="cuda")
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("inspect", help="layer-by-layer architecture summary")
    s.add_argument("ckpt", nargs="?")
    s.add_argument("--family")
    s.add_argument("--res", type=int)
    s.add_argument("--preset", default="auto", help="GAN preset, or diffusion size: edm2 xs/s/m.. ; dit/sit S/2, XL/2..")
    s.add_argument("--classes", type=int, default=0, help="number of classes (diffusion --family)")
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
    s.add_argument("--num-steps", type=int, help="diffusion sampling steps")
    s.add_argument("--guidance", type=float, help="diffusion guidance")
    s.add_argument("--device", default="cuda")
    s.set_defaults(fn=cmd_fid)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
