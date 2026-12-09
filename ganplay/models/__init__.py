"""Model registry: every GAN family exposes the same tiny interface.

    G(z, c) -> image in ~[-1, 1], shape [B, C, H, W]   (attrs: z_dim, c_dim, img_resolution, img_channels)
    D(img, c) -> logits, shape [B]                      (method: blocks_input_to_output() for FreezeD)
"""
from __future__ import annotations

from . import gat, r3gan, stylegan2

FAMILIES = {
    "stylegan2": dict(
        module=stylegan2,
        loss="stylegan2",
        paper="Analyzing and Improving the Image Quality of StyleGAN (Karras et al. 2020) + ADA (2020)",
        presets=["auto", "stylegan2", "paper256", "paper512", "cifar", "small"],
        notes="Style-based generator w/ weight demodulation. Best ecosystem of pretrained weights -> "
              "the default choice for transfer learning.",
    ),
    "r3gan": dict(
        module=r3gan,
        loss="r3gan",
        paper="The GAN is dead; long live the GAN! A Modern GAN Baseline (Huang et al., NeurIPS 2024)",
        presets=["base (width_mult=0.75)", "small (width_mult=0.25)"],
        notes="Modern minimalist baseline: grouped-conv ResNet, no normalization, RpGAN + R1 + R2 loss. "
              "Very stable from scratch.",
    ),
    "gat": dict(
        module=gat,
        loss="gat",
        paper="Scalable GANs with Transformers - GAT (ICML 2026)",
        presets=["S/2", "B/2", "L/2", "XL/2", "(patch /4, /8 too)"],
        notes="Pure-ViT G and D in SD-VAE latent space, multi-level noise-perturbed guidance (MNG), "
              "RpGAN + approximated R1/R2. SOTA one-step GAN with public code (ImageNet-256 FID 2.18).",
    ),
}


def build(family: str, G_kwargs: dict, D_kwargs: dict):
    mod = FAMILIES[family]["module"]
    return mod.Generator(**G_kwargs), mod.Discriminator(**D_kwargs)


def preset(family: str, resolution: int, name: str = "auto", c_dim: int = 0):
    """Return (G_kwargs, D_kwargs) for a family at a given resolution."""
    if family == "stylegan2":
        G_kwargs, D_kwargs = stylegan2.preset(resolution, name)
        G_kwargs["c_dim"] = D_kwargs["c_dim"] = c_dim
        return G_kwargs, D_kwargs
    if family == "r3gan":
        width = {"auto": 0.75, "base": 0.75, "small": 0.25, "tiny": 0.125}.get(name)
        if width is None:
            width = float(name)
        return r3gan.preset(resolution, width_mult=width, c_dim=c_dim)
    if family == "gat":
        return gat.preset(resolution, "S/2" if name == "auto" else name, c_dim=c_dim)
    raise KeyError(f"Unknown family '{family}'. Available: {list(FAMILIES)}")
