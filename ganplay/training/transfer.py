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
