"""Stable Diffusion VAE (AutoencoderKL, f=8, 4 latent channels) - native, no `diffusers` dependency.

Parameter names follow diffusers, so `stabilityai/sd-vae-ft-mse` / `sd-vae-ft-ema` safetensors load strictly
(old-style attention names `query/key/value/proj_attn` are remapped automatically).

Latent conventions differ per model family - see `LatentCodec`:
  * DiT / SiT      : pixels in [-1, 1],  latent = vae_mean_or_sample * 0.18215
  * EDM2 (img512)  : pixels in [0, 1],   latent = (sample - raw_mean) * 0.5 / raw_std   (per channel)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResnetBlock2D(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, cin, eps=1e-6)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, cout, eps=1e-6)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return (self.conv_shortcut(x) if self.conv_shortcut is not None else x) + h


class AttnBlock(nn.Module):
    """Single-head spatial self-attention (diffusers `Attention` with group norm)."""

    def __init__(self, c):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, c, eps=1e-6)
        self.to_q, self.to_k, self.to_v = nn.Linear(c, c), nn.Linear(c, c), nn.Linear(c, c)
        self.to_out = nn.ModuleList([nn.Linear(c, c)])

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.group_norm(x).view(B, C, H * W).transpose(1, 2)
        q, k, v = self.to_q(h)[:, None], self.to_k(h)[:, None], self.to_v(h)[:, None]
        h = F.scaled_dot_product_attention(q, k, v)[:, 0]
        h = self.to_out[0](h).transpose(1, 2).reshape(B, C, H, W)
        return x + h


class MidBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(c, c), ResnetBlock2D(c, c)])
        self.attentions = nn.ModuleList([AttnBlock(c)])

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class DownBlock(nn.Module):
    def __init__(self, cin, cout, layers, down):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(cin if i == 0 else cout, cout) for i in range(layers)])
        self.downsamplers = nn.ModuleList([Downsample(cout)]) if down else None

    def forward(self, x):
        for r in self.resnets:
            x = r(x)
        return self.downsamplers[0](x) if self.downsamplers is not None else x


class UpBlock(nn.Module):
    def __init__(self, cin, cout, layers, up):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(cin if i == 0 else cout, cout) for i in range(layers)])
        self.upsamplers = nn.ModuleList([Upsample(cout)]) if up else None

    def forward(self, x):
        for r in self.resnets:
            x = r(x)
        return self.upsamplers[0](x) if self.upsamplers is not None else x


class Encoder(nn.Module):
    def __init__(self, ch=(128, 256, 512, 512), layers=2, z=4):
        super().__init__()
        self.conv_in = nn.Conv2d(3, ch[0], 3, padding=1)
        self.down_blocks = nn.ModuleList(
            [DownBlock(ch[max(i - 1, 0)], ch[i], layers, i < len(ch) - 1) for i in range(len(ch))])
        self.mid_block = MidBlock(ch[-1])
        self.conv_norm_out = nn.GroupNorm(32, ch[-1], eps=1e-6)
        self.conv_out = nn.Conv2d(ch[-1], 2 * z, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for b in self.down_blocks:
            x = b(x)
        return self.conv_out(F.silu(self.conv_norm_out(self.mid_block(x))))


class Decoder(nn.Module):
    def __init__(self, ch=(128, 256, 512, 512), layers=2, z=4):
        super().__init__()
        rch = list(reversed(ch))
        self.conv_in = nn.Conv2d(z, rch[0], 3, padding=1)
        self.mid_block = MidBlock(rch[0])
        self.up_blocks = nn.ModuleList(
            [UpBlock(rch[max(i - 1, 0)], rch[i], layers + 1, i < len(ch) - 1) for i in range(len(ch))])
        self.conv_norm_out = nn.GroupNorm(32, ch[0], eps=1e-6)
        self.conv_out = nn.Conv2d(ch[0], 3, 3, padding=1)

    def forward(self, z):
        x = self.mid_block(self.conv_in(z))
        for b in self.up_blocks:
            x = b(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class AutoencoderKL(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.quant_conv = nn.Conv2d(8, 8, 1)
        self.post_quant_conv = nn.Conv2d(4, 4, 1)

    def encode(self, x):
        """x in [-1, 1] -> (mean, std) of the diagonal Gaussian posterior."""
        mean, logvar = self.quant_conv(self.encoder(x)).chunk(2, dim=1)
        return mean, torch.exp(0.5 * logvar.clamp(-30.0, 20.0))

    def decode(self, z):
        return self.decoder(self.post_quant_conv(z))


_OLD_ATTN = {"query.": "to_q.", "key.": "to_k.", "value.": "to_v.", "proj_attn.": "to_out.0."}


def load_vae(path, device="cpu", dtype=torch.float32) -> AutoencoderKL:
    from safetensors.torch import load_file
    sd = load_file(path) if path.endswith(".safetensors") else torch.load(path, map_location="cpu", weights_only=True)
    fixed = {}
    for k, v in sd.items():
        if ".attentions." in k:
            for old, new in _OLD_ATTN.items():
                k = k.replace(f".{old}", f".{new}")
            if v.ndim == 4:  # old checkpoints stored attention projections as 1x1 convs
                v = v[:, :, 0, 0]
        fixed[k] = v
    vae = AutoencoderKL()
    vae.load_state_dict(fixed, strict=True)
    return vae.eval().requires_grad_(False).to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------- latent conventions


class LatentCodec:
    """Pixels (uint8-range float [0,255] or [-1,1]) <-> model latents, per family convention."""

    def __init__(self, vae: AutoencoderKL, style: str = "sd", batch_size: int = 8):
        self.vae, self.style, self.batch_size = vae, style, batch_size
        if style == "edm2":
            raw_mean = np.float32([5.81, 3.25, 0.12, -2.15])
            raw_std = np.float32([4.17, 4.62, 3.71, 3.28])
            self.scale = torch.from_numpy(0.5 / raw_std).view(1, -1, 1, 1)
            self.bias = torch.from_numpy(-raw_mean * (0.5 / raw_std)).view(1, -1, 1, 1)

    def _vae_dtype(self):
        return next(self.vae.parameters()).dtype

    @torch.no_grad()
    def encode(self, img, sample=True):
        """img in [-1, 1] -> latents."""
        outs = []
        for x in img.split(self.batch_size):
            x = x.to(self._vae_dtype())
            if self.style == "edm2":
                x = (x + 1) / 2  # EDM2 feeds [0, 1] pixels to the VAE
            mean, std = self.vae.encode(x)
            z = (mean + torch.randn_like(mean) * std) if sample else mean
            outs.append(z.float())
        z = torch.cat(outs)
        if self.style == "edm2":
            return z * self.scale.to(z.device) + self.bias.to(z.device)
        return z * 0.18215

    @torch.no_grad()
    def decode(self, z):
        """latents -> img in [-1, 1]."""
        z = z.float()
        z = (z - self.bias.to(z.device)) / self.scale.to(z.device) if self.style == "edm2" else z / 0.18215
        outs = [self.vae.decode(b.to(self._vae_dtype())).float() for b in z.split(self.batch_size)]
        x = torch.cat(outs)
        return x.clamp(0, 1) * 2 - 1 if self.style == "edm2" else x.clamp(-1, 1)
