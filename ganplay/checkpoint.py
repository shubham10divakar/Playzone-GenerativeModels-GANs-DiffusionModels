"""Save / load checkpoints. Understands native `.pt` files and NVIDIA-style `.pkl` files.

Native checkpoint layout (plain tensors + python types; safe to load with weights_only=True):
    {family, G_kwargs, D_kwargs, G, D, G_ema (state dicts), cur_nimg, config, extra}
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

import torch

import argparse

from . import legacy

# official GAT checkpoints pickle their argparse Namespace next to the weights; it is plain data
torch.serialization.add_safe_globals([argparse.Namespace])
from .models import FAMILIES, build


@dataclass
class Loaded:
    family: str
    G_kwargs: dict
    D_kwargs: dict
    G: torch.nn.Module
    D: torch.nn.Module | None
    G_ema: torch.nn.Module
    cur_nimg: int = 0
    config: dict = field(default_factory=dict)
    source: str = ""
    extra: dict = field(default_factory=dict)  # trainer state (optimizers, ADA p, ...) in native .pt
    module_src: dict = field(default_factory=dict)  # embedded source code (NVIDIA pickles only)


def save(path, family, G, D, G_ema, G_kwargs, D_kwargs, cur_nimg=0, config=None, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(dict(family=family, G_kwargs=G_kwargs, D_kwargs=D_kwargs,
                    G=G.state_dict(), D=D.state_dict(), G_ema=G_ema.state_dict(),
                    cur_nimg=int(cur_nimg), config=config or {}, extra=extra or {}), path)


# ----------------------------------------------------------------------------
# Kwarg translation from official repos -> ganplay constructors.

def _r3gan_kwargs(kw: dict, is_generator: bool):
    c_dim = kw.get("c_dim", 0)
    out = dict(c_dim=c_dim, img_resolution=kw.get("img_resolution"), img_channels=3,
               width_per_stage=list(kw["WidthPerStage"]), cardinality_per_stage=list(kw["CardinalityPerStage"]),
               blocks_per_stage=list(kw["BlocksPerStage"]), expansion=kw["ExpansionFactor"],
               c_embed_dim=kw.get("ConditionEmbeddingDimension", 0) or 0,
               kernel_size=kw.get("KernelSize", 3), resample_filter=tuple(kw.get("ResamplingFilter", (1, 2, 1))))
    if is_generator:
        out["z_dim"] = kw["NoiseDimension"]
    if out["img_resolution"] is None:
        out["img_resolution"] = 4 * 2 ** (len(out["width_per_stage"]) - 1)
    return out


def _infer_r3gan_kwargs(sd: dict, is_generator: bool, attrs: dict):
    """Official R3GAN pickles don't store constructor kwargs -> reconstruct them from tensor shapes."""
    from math import comb
    stages = sorted({int(k.split(".")[1]) for k in sd if k.startswith("MainLayers.")})
    widths, cards, blocks = [], [], []
    expansion, kernel_size = 2, 3
    for s in stages:
        pre = f"MainLayers.{s}.Layers."
        idxs = sorted({int(k[len(pre):].split(".")[0]) for k in sd if k.startswith(pre)})
        res_idx = [i for i in idxs if f"{pre}{i}.LinearLayer1.Layer.weight" in sd]
        w1 = sd[f"{pre}{res_idx[0]}.LinearLayer1.Layer.weight"]
        w2 = sd[f"{pre}{res_idx[0]}.LinearLayer2.Layer.weight"]
        widths.append(w1.shape[1])
        cards.append(w2.shape[0] // w2.shape[1])
        blocks.append(len(res_idx))
        expansion, kernel_size = w1.shape[0] // w1.shape[1], w2.shape[-1]
    kern = next((v for k, v in sd.items() if k.endswith("Resampler.Kernel")), None)
    n = 3 if kern is None else kern.shape[-1] - 1  # kernel = convolve(filter, [1, 1])
    filt = tuple(comb(n - 1, i) for i in range(n))  # binomial filter, e.g. (1, 2, 1)
    emb = sd.get("EmbeddingLayer.weight")
    c_dim, c_embed = (emb.shape[1], emb.shape[0]) if emb is not None else (0, 0)
    out = dict(c_dim=c_dim, img_resolution=4 * 2 ** (len(stages) - 1), img_channels=3, width_per_stage=widths,
               cardinality_per_stage=cards, blocks_per_stage=blocks, expansion=expansion, c_embed_dim=c_embed,
               kernel_size=kernel_size, resample_filter=filt)
    if is_generator:
        in_dim = sd["MainLayers.0.Layers.0.LinearLayer.weight"].shape[1]
        out["z_dim"] = attrs.get("z_dim", in_dim - c_embed)
    return out


def _strip_prefix(sd, prefix):
    if all(k.startswith(prefix) for k in sd):
        return {k[len(prefix):]: v for k, v in sd.items()}
    return sd


def _load_pkl(path, device):
    nets = legacy.read_pickle(path)
    g_info = nets.get("G_ema") or nets.get("G")
    if g_info is None:
        raise ValueError(f"{path}: no G / G_ema in pickle (keys: {list(nets)})")
    family = legacy.detect_family(g_info.class_name, g_info.state_dict, g_info.init_kwargs, g_info.module_src)
    module_src = {k: v.module_src for k, v in nets.items() if isinstance(v, legacy.NetInfo) and v.module_src}

    def kwargs_of(info, is_g):
        if family == "stylegan2":
            return copy.deepcopy(info.init_kwargs)
        if family == "r3gan":
            if "WidthPerStage" in info.init_kwargs:
                return _r3gan_kwargs(info.init_kwargs, is_g)
            return _infer_r3gan_kwargs(_strip_prefix(info.state_dict, "Model."), is_g, info.attrs)
        raise NotImplementedError(
            f"'{info.class_name}' ({family}) has no native ganplay implementation yet. "
            f"Use the official repo in third_party/ for this checkpoint.")

    G_kwargs = kwargs_of(g_info, True)
    d_info = nets.get("D")
    D_kwargs = kwargs_of(d_info, False) if isinstance(d_info, legacy.NetInfo) else None

    mod = FAMILIES[family]["module"]

    def make(info, is_g):
        net = mod.Generator(**G_kwargs) if is_g else mod.Discriminator(**D_kwargs)
        sd = _strip_prefix(info.state_dict, "Model.")
        net.load_state_dict(sd, strict=True)
        return net.to(device)

    G_ema = make(g_info, True)
    G = make(nets["G"], True) if isinstance(nets.get("G"), legacy.NetInfo) else copy.deepcopy(G_ema)
    D = make(d_info, False) if D_kwargs is not None else None
    return Loaded(family, G_kwargs, D_kwargs or {}, G, D, G_ema, source=path, module_src=module_src)


def load(path, device="cpu") -> Loaded:
    """Load any supported checkpoint (native .pt or NVIDIA/R3GAN .pkl) into ganplay modules."""
    if path.endswith(".pkl"):
        return _load_pkl(path, device)
    # Memory-map only huge files (e.g. the 15 GB official GAT checkpoint). On Windows a mapped file can't be
    # overwritten while any tensor still references it, which would break saving latest.pt after a resume.
    big = os.path.getsize(path) > 4 * 2 ** 30
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=big)
    except RuntimeError:  # legacy (non-zip) torch files can't be memory-mapped
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    from .models import gat
    if gat.is_official(ckpt):  # official GAT checkpoint (generator / discriminator / ema)
        G_kw, D_kw, G, D, G_ema = gat.load_official(ckpt)
        return Loaded("gat", G_kw, D_kw, G.to(device), None if D is None else D.to(device), G_ema.to(device),
                      cur_nimg=0, source=path)
    family = ckpt["family"]
    G, D = build(family, ckpt["G_kwargs"], ckpt["D_kwargs"])
    G_ema, _ = build(family, ckpt["G_kwargs"], ckpt["D_kwargs"])
    G.load_state_dict(ckpt["G"])
    D.load_state_dict(ckpt["D"])
    G_ema.load_state_dict(ckpt["G_ema"])
    return Loaded(family, ckpt["G_kwargs"], ckpt["D_kwargs"], G.to(device), D.to(device), G_ema.to(device),
                  cur_nimg=ckpt.get("cur_nimg", 0), config=ckpt.get("config", {}), source=path,
                  extra=ckpt.get("extra", {}))
