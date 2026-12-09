"""Import the official GAT networks from third_party/GAT without timm / einops / triton.

Only used by tests to check that ganplay.models.gat is numerically identical to the reference code.
"""
from __future__ import annotations

import importlib
import os
import sys
import types

import torch
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(__file__), "..", "third_party", "GAT")


def _stub_modules():
    # --- timm: only PatchEmbed / Mlp are imported by the GAT networks
    class PatchEmbed(nn.Module):
        def __init__(self, img_size, patch_size, in_chans, embed_dim, bias=True):
            super().__init__()
            self.patch_size = (patch_size, patch_size)
            self.num_patches = (img_size // patch_size) ** 2
            self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size, bias=bias)

        def forward(self, x):
            return self.proj(x).flatten(2).transpose(1, 2)

    timm = types.ModuleType("timm")
    models = types.ModuleType("timm.models")
    vt = types.ModuleType("timm.models.vision_transformer")
    vt.PatchEmbed, vt.Mlp = PatchEmbed, nn.Identity
    timm.models, models.vision_transformer = models, vt

    # --- einops: the three patterns used by models/pos_embed.py
    einops = types.ModuleType("einops")

    def rearrange(x, pattern, r=None):
        if pattern == "... (d r) -> ... d r":
            return x.unflatten(-1, (-1, r))
        if pattern == "... d r -> ... (d r)":
            return x.flatten(-2)
        raise NotImplementedError(pattern)

    def repeat(x, pattern, r=None):
        if pattern == "... n -> ... (n r)":
            return x.repeat_interleave(r, dim=-1)
        raise NotImplementedError(pattern)

    einops.rearrange, einops.repeat = rearrange, repeat
    sys.modules.update({"timm": timm, "timm.models": models, "timm.models.vision_transformer": vt,
                        "einops": einops})


def load():
    """-> (generator module, discriminator module) of the official code."""
    _stub_modules()
    real_compile = torch.compile
    torch.compile = lambda *a, **k: (lambda f: f)  # pos_embed decorates forward with torch.compile
    sys.path.insert(0, os.path.abspath(ROOT))
    try:
        for m in [m for m in sys.modules if m == "models" or m.startswith("models.")]:
            del sys.modules[m]
        gen = importlib.import_module("models.generator")
        disc = importlib.import_module("models.discriminator")
    finally:
        sys.path.pop(0)
        torch.compile = real_compile
    return gen, disc
