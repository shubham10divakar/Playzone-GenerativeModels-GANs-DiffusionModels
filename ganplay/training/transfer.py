"""Transfer-learning helpers: which parts of a pretrained GAN to freeze while fine-tuning.

Common recipes (combine freely):
  * FreezeD  (Mo et al. 2020)       - freeze the first N discriminator blocks (closest to the image).
                                      Low-level D features transfer well; few-shot training gets stabler.
  * Freeze G mapping                - keep the latent space (w) of the source domain; good when target is
                                      close to source (e.g. faces -> paintings of faces).
  * Freeze G coarse blocks          - keep pose/layout (low-res synthesis blocks), adapt texture/color.
  * ADA / DiffAugment               - see ganplay/data/augment.py; essential for < ~5k images.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _set_trainable(module: nn.Module, trainable: bool):
    for p in module.parameters():
        p.requires_grad_(trainable)


def d_blocks(D) -> list[str]:
    return D.blocks_input_to_output()


def g_blocks(family: str, G) -> list[str]:
    """Generator blocks ordered from coarse (low-res) to fine (high-res)."""
    if family == "stylegan2":
        return [f"synthesis.b{res}" for res in G.synthesis.block_resolutions]
    if family == "r3gan":
        return [f"MainLayers.{i}" for i in range(len(G.MainLayers))]
    if family == "gat":
        return [f"blocks.{i}" for i in range(len(G.blocks))]
    raise KeyError(family)


def apply_freezing(family: str, G, D, freeze_d: int = 0, freeze_g_mapping: bool = False, freeze_g_blocks: int = 0,
                   verbose: bool = True) -> dict:
    """Freeze parts of G / D in place. Returns a summary dict (trainable param counts, frozen names)."""
    frozen = []
    if freeze_d > 0:
        for name in d_blocks(D)[:freeze_d]:
            _set_trainable(D.get_submodule(name), False)
            frozen.append(f"D.{name}")
    if freeze_g_mapping:
        if family == "stylegan2":
            _set_trainable(G.mapping, False)
            frozen.append("G.mapping")
        elif verbose:
            print(f"  (freeze_g_mapping ignored: {family} has no mapping network)")
    if freeze_g_blocks > 0:
        for name in g_blocks(family, G)[:freeze_g_blocks]:
            _set_trainable(G.get_submodule(name), False)
            frozen.append(f"G.{name}")

    def count(m, trainable_only):
        return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)

    summary = dict(frozen=frozen,
                   G_trainable=count(G, True), G_total=count(G, False),
                   D_trainable=count(D, True), D_total=count(D, False))
    if verbose and frozen:
        print("  frozen:", ", ".join(frozen))
        print(f"  trainable params  G {summary['G_trainable'] / 1e6:.2f}M / {summary['G_total'] / 1e6:.2f}M"
              f"   D {summary['D_trainable'] / 1e6:.2f}M / {summary['D_total'] / 1e6:.2f}M")
    return summary


def _copy_matching(dst: nn.Module, src_sd: dict) -> list[str]:
    """Copy every tensor whose name and shape match; return names left at their fresh init."""
    dst_sd = dst.state_dict()
    fresh = []
    for k, v in dst_sd.items():
        if k in src_sd and src_sd[k].shape == v.shape:
            v.copy_(src_sd[k])
        else:
            fresh.append(k)
    return fresh


@torch.no_grad()
def make_conditional(family: str, G, D, G_kwargs: dict, D_kwargs: dict, c_dim: int, verbose: bool = True):
    """Unconditional pretrained G/D -> class-conditional G/D with `c_dim` classes (StyleGAN2).

    Every pretrained weight is kept. New pieces:
      G.mapping.embed           class embedding (fresh)
      G.mapping.fc0             input grows from z_dim to z_dim + embed: the z columns keep the pretrained
                                weights (rescaled for the equalized-lr gain), class columns start at 0, so at
                                step 0 the generator draws exactly what the source model drew, for every class
      D.mapping, D.b4.out       projection-discriminator head (fresh), as in StyleGAN2-ADA's conditional D
    Returns (G, D, G_kwargs, D_kwargs, fresh_param_names).
    """
    import copy

    from ..models import build
    if family != "stylegan2":
        raise NotImplementedError(f"make_conditional: only stylegan2 for now (got {family})")
    G_kwargs, D_kwargs = copy.deepcopy(G_kwargs), copy.deepcopy(D_kwargs)
    G_kwargs["c_dim"] = D_kwargs["c_dim"] = c_dim
    G2, D2 = build(family, G_kwargs, D_kwargs)
    g_sd = G.state_dict()
    fresh_g = _copy_matching(G2, g_sd)
    fc0_new, fc0_old = G2.mapping.fc0, g_sd["mapping.fc0.weight"]
    z_dim = fc0_old.shape[1]
    gain_ratio = (fc0_new.in_features / z_dim) ** 0.5  # keep weight * weight_gain unchanged
    fc0_new.weight.zero_()
    fc0_new.weight[:, :z_dim].copy_(fc0_old * gain_ratio)
    fresh_g = [k for k in fresh_g if k != "mapping.fc0.weight"] + ["mapping.fc0.weight[class cols]"]
    fresh_d = _copy_matching(D2, D.state_dict())
    if verbose:
        print(f"  unconditional -> conditional (c_dim={c_dim}); fresh: G[{', '.join(fresh_g)}] "
              f"D[{', '.join(sorted({k.rsplit('.', 1)[0] for k in fresh_d}))}]")
    return G2, D2, G_kwargs, D_kwargs, fresh_g + fresh_d


def adapt_conditioning(family, G, D, G_kwargs, D_kwargs, target_c_dim):
    """Pretrained net is unconditional but the target dataset has labels (or vice versa).

    Simplest robust option: drop labels (train unconditional). Returns the c_dim to use.
    """
    src_c = G_kwargs.get("c_dim", 0)
    if src_c == target_c_dim:
        return target_c_dim
    print(f"  WARNING: checkpoint c_dim={src_c} but dataset c_dim={target_c_dim}; training with "
          f"c_dim={src_c} ({'labels ignored' if src_c == 0 else 'dataset has no matching labels'}).")
    return src_c
