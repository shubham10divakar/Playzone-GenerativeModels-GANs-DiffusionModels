"""GAN objectives.

StyleGAN2Loss : non-saturating logistic loss + lazy R1 on reals + style mixing (StyleGAN2-ADA recipe).
R3GANLoss     : relativistic pairing loss (RpGAN) + zero-centered R1 (reals) and R2 (fakes) every step.

Both expose:
    d_step(real, real_c, gen_z, gen_c, gamma, do_reg) -> (loss_tensor, stats)
    g_step(real, real_c, gen_z, gen_c)                -> (loss_tensor, stats)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _grad_penalty(samples, logits):
    (g,) = torch.autograd.grad(outputs=logits.sum(), inputs=samples, create_graph=True)
    return g.square().sum(dim=[1, 2, 3])


class StyleGAN2Loss:
    def __init__(self, G, D, augment=None, style_mixing_prob=0.9, r1_interval=16):
        self.G, self.D, self.augment = G, D, augment or (lambda x: x)
        self.style_mixing_prob = style_mixing_prob
        self.r1_interval = r1_interval

    def _generate(self, z, c):
        ws = self.G.mapping(z, c, update_emas=True)
        if self.style_mixing_prob > 0:
            cutoff = torch.randint(1, ws.shape[1], (), device=ws.device)
            cutoff = torch.where(torch.rand([], device=ws.device) < self.style_mixing_prob, cutoff,
                                 torch.full_like(cutoff, ws.shape[1]))
            ws2 = self.G.mapping(torch.randn_like(z), c)
            idx = torch.arange(ws.shape[1], device=ws.device)[None, :, None]
            ws = torch.where(idx < cutoff, ws, ws2)
        return self.G.synthesis(ws)

    def _D(self, img, c):
        return self.D(self.augment(img), c)

    def g_step(self, real, real_c, gen_z, gen_c):
        fake_logits = self._D(self._generate(gen_z, gen_c), gen_c)
        loss = F.softplus(-fake_logits).mean()
        return loss, {"G/loss": loss.item(), "scores/fake": fake_logits.mean().item()}

    def d_step(self, real, real_c, gen_z, gen_c, gamma, do_reg):
        with torch.no_grad():
            fake = self._generate(gen_z, gen_c)
        fake_logits = self._D(fake, gen_c)
        real_req = real.detach().requires_grad_(do_reg and gamma > 0)
        real_logits = self._D(real_req, real_c)
        loss = F.softplus(fake_logits).mean() + F.softplus(-real_logits).mean()
        stats = {"D/loss": loss.item(), "scores/real": real_logits.mean().item(),
                 "scores/fake": fake_logits.mean().item()}
        if do_reg and gamma > 0:
            r1 = _grad_penalty(real_req, real_logits)
            # Lazy regularization: penalize every `r1_interval` steps with scaled weight.
            loss = loss + (gamma / 2) * r1.mean() * self.r1_interval
            stats["D/r1"] = r1.mean().item()
        return loss, stats, real_logits.detach()


class R3GANLoss:
    def __init__(self, G, D, augment=None):
        self.G, self.D, self.augment = G, D, augment or (lambda x: x)

    def _D(self, img, c):
        return self.D(self.augment(img), c)

    def g_step(self, real, real_c, gen_z, gen_c):
        fake_logits = self._D(self.G(gen_z, gen_c), gen_c)
        real_logits = self._D(real.detach(), real_c)
        rel = fake_logits - real_logits
        loss = F.softplus(-rel).mean()
        return loss, {"G/loss": loss.item(), "scores/rel_fake": rel.mean().item()}

    def d_step(self, real, real_c, gen_z, gen_c, gamma, do_reg=True):
        real_req = real.detach().requires_grad_(gamma > 0)
        with torch.no_grad():
            fake = self.G(gen_z, gen_c)
        fake_req = fake.detach().requires_grad_(gamma > 0)
        real_logits = self._D(real_req, real_c)
        fake_logits = self._D(fake_req, gen_c)
        rel = real_logits - fake_logits
        adv = F.softplus(-rel)
        stats = {"D/loss": adv.mean().item(), "scores/real": real_logits.mean().item(),
                 "scores/fake": fake_logits.mean().item()}
        loss = adv
        if gamma > 0:
            r1 = _grad_penalty(real_req, real_logits)
            r2 = _grad_penalty(fake_req, fake_logits)
            loss = adv + (gamma / 2) * (r1 + r2)
            stats.update({"D/r1": r1.mean().item(), "D/r2": r2.mean().item()})
        return loss.mean(), stats, real_logits.detach()


def build_loss(family, G, D, augment=None, **kwargs):
    if family == "stylegan2":
        return StyleGAN2Loss(G, D, augment, **kwargs)
    if family == "r3gan":
        return R3GANLoss(G, D, augment)
    raise KeyError(family)
