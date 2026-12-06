"""Differentiable augmentation for data-efficient GAN training / fine-tuning.

Two modes:
  * 'diffaug' - DiffAugment (Zhao et al., NeurIPS 2020): every op always applied (p = 1).
  * 'ada'     - same ops, but each applied with probability p, and p is tuned online with the
                ADA heuristic (Karras et al., NeurIPS 2020): r_t = E[sign(D(real))] -> target.

Augmentations are applied to BOTH real and fake images right before D, so they do not leak
into the generator's output distribution.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _brightness(x):
    return x + (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) - 0.5)


def _saturation(x):
    m = x.mean(dim=1, keepdim=True)
    return (x - m) * (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) * 2) + m


def _contrast(x):
    m = x.mean(dim=[1, 2, 3], keepdim=True)
    return (x - m) * (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) + 0.5) + m


def _translation(x, ratio=0.125):
    B, _, H, W = x.shape
    sx, sy = int(H * ratio + 0.5), int(W * ratio + 0.5)
    tx = torch.randint(-sx, sx + 1, size=[B, 1, 1], device=x.device)
    ty = torch.randint(-sy, sy + 1, size=[B, 1, 1], device=x.device)
    gb, gx, gy = torch.meshgrid(torch.arange(B, device=x.device), torch.arange(H, device=x.device),
                                torch.arange(W, device=x.device), indexing="ij")
    gx = torch.clamp(gx + tx + 1, 0, H + 1)
    gy = torch.clamp(gy + ty + 1, 0, W + 1)
    xp = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    return xp.permute(0, 2, 3, 1).contiguous()[gb, gx, gy].permute(0, 3, 1, 2)


def _cutout(x, ratio=0.5):
    B, _, H, W = x.shape
    cs = int(H * ratio + 0.5), int(W * ratio + 0.5)
    ox = torch.randint(0, H + (1 - cs[0] % 2), size=[B, 1, 1], device=x.device)
    oy = torch.randint(0, W + (1 - cs[1] % 2), size=[B, 1, 1], device=x.device)
    gb, gx, gy = torch.meshgrid(torch.arange(B, device=x.device), torch.arange(cs[0], device=x.device),
                                torch.arange(cs[1], device=x.device), indexing="ij")
    gx = torch.clamp(gx + ox - cs[0] // 2, min=0, max=H - 1)
    gy = torch.clamp(gy + oy - cs[1] // 2, min=0, max=W - 1)
    mask = torch.ones(B, H, W, dtype=x.dtype, device=x.device)
    mask[gb, gx, gy] = 0
    return x * mask.unsqueeze(1)


def _flip(x):
    return x.flip(3)


OPS = {
    "color": [_brightness, _saturation, _contrast],
    "translation": [_translation],
    "cutout": [_cutout],
    "flip": [_flip],
}


class Augment(torch.nn.Module):
    def __init__(self, mode="ada", policy="color,translation,cutout", p=0.0, target=0.6, ada_kimg=100,
                 interval=4, p_max=0.8):
        super().__init__()
        assert mode in ("none", "diffaug", "ada", "fixed")
        self.mode = mode
        self.policy = [s.strip() for s in policy.split(",") if s.strip()]
        for s in self.policy:
            assert s in OPS, f"unknown augment op '{s}', choose from {list(OPS)}"
        self.p = 1.0 if mode == "diffaug" else (0.0 if mode == "none" else float(p))
        self.target, self.ada_kimg, self.interval, self.p_max = target, ada_kimg, interval, p_max
        self._signs = []

    def forward(self, x):
        if self.mode == "none" or self.p <= 0:
            return x
        for name in self.policy:
            for op in OPS[name]:
                if self.p >= 1:
                    x = op(x)
                else:
                    mask = (torch.rand(x.size(0), 1, 1, 1, device=x.device) < self.p).to(x.dtype)
                    x = mask * op(x) + (1 - mask) * x
        return x

    @torch.no_grad()
    def accumulate(self, real_logits):
        if self.mode == "ada":
            self._signs.append(real_logits.detach().sign().mean().item())

    def update(self, batch_size):
        """Call every `interval` D steps. Returns the current r_t (or None)."""
        if self.mode != "ada" or not self._signs:
            return None
        rt = sum(self._signs) / len(self._signs)
        self._signs.clear()
        adjust = (1 if rt > self.target else -1) * (batch_size * self.interval) / (self.ada_kimg * 1000)
        self.p = float(min(max(self.p + adjust, 0.0), self.p_max))
        return rt
