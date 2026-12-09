"""GAT objective (port of third_party/GAT/losses/Rp_loss.py).

* Relativistic pairing GAN loss (RpGAN, as R3GAN):   D: softplus(-(D(real) - D(fake)))   G: softplus(-(D(fake) - D(real)))
* MNG (Multi-level Noise-perturbed image Guidance): the generator's 4 intermediate latents are noised with a
  cumulative schedule (coarse scale = most noise, final scale = ~none); reals are replicated 4x and noised the
  same way; D sees all 4 at once (concatenated on channels).
* DiffAugment (color, translation, cutout, flip) on latents, the same random parameters for all 4 scales.
* R1 / R2 zero-centred gradient penalties. "approx" (official default) is a finite difference:
      ((D(x) - D(x + 0.01 * eps)) / 0.01)^2      (same augmentation + MNG noise replayed)
  which needs no double-backward, so it is cheap and works with fused attention kernels.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------- DiffAugment with parameter replay


def _brightness_saturation_contrast(x, params=None, p=0.5):
    if params is None:
        B = x.size(0)
        r = lambda: torch.rand(B, 1, 1, 1, dtype=x.dtype, device=x.device)  # noqa: E731
        params = [torch.rand(B, device=x.device) < p, r(), x.mean(dim=1, keepdim=True), r(),
                  x.mean(dim=[1, 2, 3], keepdim=True), r()]
    mask, nb, m_sat, ns, m_con, nc = params
    y = x + (nb - 0.5)
    y = (y - m_sat) * (ns * 2) + m_sat
    y = (y - m_con) * (nc + 0.5) + m_con
    return torch.where(mask[:, None, None, None], y, x), params


def _translation(x, params=None, ratio=0.125):
    if params is None:
        sx, sy = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
        tx = torch.randint(-sx, sx + 1, size=[x.size(0), 1, 1], device=x.device)
        ty = torch.randint(-sy, sy + 1, size=[x.size(0), 1, 1], device=x.device)
        params = (tx, ty, x.shape[2], x.shape[3])
    else:
        tx, ty, h, w = params
        tx, ty = tx * h // x.shape[2], ty * w // x.shape[3]
    gb, gx, gy = torch.meshgrid(torch.arange(x.size(0), device=x.device), torch.arange(x.size(2), device=x.device),
                                torch.arange(x.size(3), device=x.device), indexing="ij")
    gx = torch.clamp(gx + tx + 1, 0, x.size(2) + 1)
    gy = torch.clamp(gy + ty + 1, 0, x.size(3) + 1)
    xp = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    return xp.permute(0, 2, 3, 1).contiguous()[gb, gx, gy].permute(0, 3, 1, 2).contiguous(), params


def _cutout(x, params=None, ratio=0.5):
    if params is None:
        size = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
        ox = torch.randint(0, x.size(2) + (1 - size[0] % 2), size=[x.size(0), 1, 1], device=x.device)
        oy = torch.randint(0, x.size(3) + (1 - size[1] % 2), size=[x.size(0), 1, 1], device=x.device)
        params = (size, ox, oy, x.shape[2], x.shape[3])
    else:
        size, ox, oy, h, w = params
        size, ox, oy = (size[0] * h // x.shape[2], size[1] * w // x.shape[3]), ox * h // x.shape[2], oy * w // x.shape[3]
    gb, gx, gy = torch.meshgrid(torch.arange(x.size(0), device=x.device), torch.arange(size[0], device=x.device),
                                torch.arange(size[1], device=x.device), indexing="ij")
    gx = torch.clamp(gx + ox - size[0] // 2, min=0, max=x.size(2) - 1)
    gy = torch.clamp(gy + oy - size[1] // 2, min=0, max=x.size(3) - 1)
    mask = torch.ones(x.size(0), x.size(2), x.size(3), dtype=x.dtype, device=x.device)
    mask[gb, gx, gy] = 0
    return x * mask.unsqueeze(1), params


def _flip(x, params=None, ratio=0.4):
    if params is None:
        params = torch.rand(x.size(0), device=x.device)
    return torch.where((params < ratio)[:, None, None, None], x.flip(3), x), params


AUGMENT_FNS = {"color": _brightness_saturation_contrast, "translation": _translation, "cutout": _cutout,
               "flip": _flip}


def diff_augment(x, policy="color,translation,cutout,flip", prob=1.0, params=None):
    """-> (augmented x, params). Pass `params` back in to replay the exact same augmentation."""
    if params is None and np.random.rand() > prob:
        return x, {}
    if params == {}:
        return x, {}
    out = {}
    for p in [p for p in policy.split(",") if p]:
        x, out[p] = AUGMENT_FNS[p](x, None if params is None else params[p])
    return x.contiguous(), out


# ---------------------------------------------------------------------------- MNG noise


def mng_schedule(n=4, min_info=0.125):
    """Noise level per scale (coarse -> fine): 1 - min_info^(1 - i/(n-1)) + 0.01  ->  [.885, .76, .51, .01]."""
    lam = np.arange(n) / (n - 1)
    return 1.0 - min_info ** (1 - lam) + 1e-2


def mng_noise(xs, seed_noise=None, min_info=0.125):
    """Cumulative noising of an [S, B, C, H, W] stack: x_i = (1 - t_i) x_i + n_i, where the noise of a coarser
    scale contains the (decayed) noise of the finer one. Returns (noised stack, per-scale seed noise)."""
    S = xs.shape[0]
    ts = list(mng_schedule(S, min_info))[::-1]  # fine -> coarse
    xs_r = list(xs)[::-1]
    if seed_noise is None:
        seed_noise = [torch.randn_like(xs_r[i]) for i in range(S)]
    cum = torch.zeros_like(xs_r[0])
    prev_t = 0.0
    out = []
    for i, t in enumerate(ts):
        decay = (1.0 - t) / (1.0 - prev_t)
        inc_var = t ** 2 - prev_t ** 2 * decay ** 2
        cum = cum * decay + seed_noise[i] * math.sqrt(inc_var)
        out.append((1 - t) * xs_r[i] + cum)
        prev_t = t
    return torch.stack(out[::-1], 0), seed_noise


# ---------------------------------------------------------------------------- loss


class GATLoss:
    def __init__(self, G, D, r1_gamma=0.1, r2_gamma=0.1, gp="approx", gp_std=0.01,
                 policy="color,translation,cutout,flip", aug_prob=1.0, mng=True, min_info=0.125):
        self.G, self.D = G, D
        self.r1_gamma, self.r2_gamma = r1_gamma, r2_gamma
        self.gp, self.gp_std = gp, gp_std
        self.policy, self.aug_prob = policy, aug_prob
        self.mng, self.min_info = mng, min_info
        if gp == "exact":  # double backward through attention: fused SDPA kernels don't support it
            from ..models.gat import Attention
            for m in D.modules():
                if isinstance(m, Attention):
                    m.fused = False

    # -- helpers -------------------------------------------------------------
    def _aug_stack(self, gen):
        """[S,B,...] generator stack -> augmented with one set of params (taken from the final scale)."""
        last, params = diff_augment(gen[-1], self.policy, self.aug_prob)
        rest = [diff_augment(g, self.policy, params=params)[0] for g in gen[:-1]]
        return torch.stack(rest + [last], 0), params

    def _prep(self, gen, real):
        """-> D inputs for fakes and reals plus what's needed to replay them for the GP."""
        if not self.mng:
            gen = gen[-1:]
        gen_aug, gparams = self._aug_stack(gen)
        real_aug, rparams = diff_augment(real, self.policy, self.aug_prob)
        real_aug = real_aug.unsqueeze(0).expand(len(gen_aug), *real_aug.shape)
        if self.mng:
            gen_aug, gnoise = mng_noise(gen_aug, min_info=self.min_info)
            real_aug, rnoise = mng_noise(real_aug, min_info=self.min_info)
        else:
            gnoise = rnoise = None
        return gen_aug, real_aug, (gparams, gnoise), (rparams, rnoise)

    def _D(self, xs, c):
        if self.D.num_scales != xs.shape[0]:  # D trained without MNG but stack has 4 scales (or vice versa)
            xs = xs[-self.D.num_scales:]
        return self.D(xs, c)

    def _approx_gp(self, data, pred, c, params, noise):
        aug_params, n = params, noise
        if data.ndim == 5:
            d = torch.stack([diff_augment(x + torch.randn_like(x) * self.gp_std, self.policy, params=aug_params)[0]
                             for x in data], 0)
        else:
            d = diff_augment(data + torch.randn_like(data) * self.gp_std, self.policy, params=aug_params)[0]
            d = d.unsqueeze(0).expand(len(n) if n is not None else 1, *d.shape)
        if n is not None:
            d, _ = mng_noise(d, seed_noise=n, min_info=self.min_info)
        return ((pred - self._D(d, c)) / self.gp_std).square()

    @staticmethod
    def _exact_gp(inp, pred):
        (g,) = torch.autograd.grad(pred.sum(), inp, create_graph=True)
        return g.square().flatten(1).sum(1) if g.ndim == 4 else g.square().sum(dim=[0, 2, 3, 4])

    # -- steps ---------------------------------------------------------------
    def g_step(self, real, c, z):
        gen = self.G(z, c, multiscale=True, update_ema=True)
        gen_aug, real_aug, _, _ = self._prep(gen, real.detach())
        fake_logits = self._D(gen_aug, c)
        with torch.no_grad():
            real_logits = self._D(real_aug, c)
        loss = F.softplus(-(fake_logits - real_logits)).mean()
        return loss, {"G/loss": loss.item(), "scores/fake": fake_logits.mean().item()}

    def d_step(self, real, c, z):
        with torch.no_grad():
            gen = self.G(z, c, multiscale=True)
        exact = self.gp == "exact"
        real = real.detach().requires_grad_(exact and self.r1_gamma > 0)
        gen = gen.detach().requires_grad_(exact and self.r2_gamma > 0)
        gen_aug, real_aug, (gp_, gn), (rp, rn) = self._prep(gen, real)
        fake_logits = self._D(gen_aug, c)
        real_logits = self._D(real_aug, c)
        adv = F.softplus(-(real_logits - fake_logits))
        loss = adv.mean()
        stats = {"D/loss": loss.item(), "scores/real": real_logits.mean().item(),
                 "scores/fake": fake_logits.mean().item()}
        if self.r1_gamma > 0:
            r1 = self._exact_gp(real, real_logits) if exact else self._approx_gp(real, real_logits, c, rp, rn)
            loss = loss + self.r1_gamma / 2 * r1.mean()
            stats["D/r1"] = r1.mean().item()
        if self.r2_gamma > 0:
            g_in = gen if self.mng else gen[-1:]
            r2 = self._exact_gp(g_in, fake_logits) if exact else self._approx_gp(g_in, fake_logits, c, gp_, gn)
            loss = loss + self.r2_gamma / 2 * r2.mean()
            stats["D/r2"] = r2.mean().item()
        return loss, stats
