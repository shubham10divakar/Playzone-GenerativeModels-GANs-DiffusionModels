"""GAT - Generative Adversarial Transformers ("Scalable GANs with Transformers", ICML 2026).

Pure-PyTorch port of github.com/hse1032/GAT (third_party/GAT). Parameter / buffer names match the official
code, so official checkpoints (`gat-xl-2-256.pt`: generator / discriminator / ema) load with strict=True.
No timm / einops / xformers / torch.compile needed.

Both networks work on the 32x32x4 latent grid of the frozen SD-VAE (256px images).

Generator (GATGenerator)
    z [B,64] + class -> w = latent_embedder(cat(norm(embed(y)), norm(z)))            (StyleGAN-like mapping)
    tokens = fixed 2D sin-cos grid (the "x" input is multiplied by 0: a constant input, like StyleGAN's)
    depth x GATBlock: RMSNorm -> modulate(scale from w) -> MHA (qk-RMSNorm + 2D RoPE) -> gate(w)
                      RMSNorm -> modulate -> SwiGLU MLP -> gate(w)
    Multi-level Noise-perturbed image Guidance (MNG): 4 FinalLayers read the tokens after blocks
    depth/4-1, 2*depth/4-1, ... and their outputs are accumulated -> 4 progressively refined latents.
    The last one is the sample; all 4 go to D during training.

Discriminator (GATDiscriminator)
    input = the 4 MNG latents (noised with a decreasing noise schedule, see ganplay/training/gat_trainer.py)
            concatenated on channels -> patch embed + sin-cos pos + [cls] token
    depth x pre-norm transformer block (RMSNorm, MHA w/ qk-norm + RoPE, SwiGLU, LayerScale 0.1)
    logit = <final_layer([cls]), class_embedding(y)>   (projection discriminator)
    optional `proj` MLP: aligns D features with DINOv2 (REPA-style); only used when a DINOv2 encoder is on.

Sizes: S (12x384, 6 heads), B (12x768), L (24x1024), XL (28x1152); patch 2 / 4 / 8.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SIZES = {  # depth, hidden, heads
    "S": (12, 384, 6),
    "B": (12, 768, 12),
    "L": (24, 1024, 16),
    "XL": (28, 1152, 16),
}

# ---------------------------------------------------------------------------- shared layers


def normalize_2nd_moment(x, dim=1, eps=1e-8):
    return x * (x.square().mean(dim=dim, keepdim=True) + eps).rsqrt()


def modulate(x, scale, shift=None):
    x = x * (1 + scale.unsqueeze(1))
    return x if shift is None else x + shift.unsqueeze(1)


class EqualLinear(nn.Module):
    """Linear layer with a learning-rate multiplier (equalized lr), as in the official mapping network."""

    def __init__(self, in_dim, out_dim, bias=True, lr_mult=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        self.lr_mult = lr_mult
        nn.init.xavier_uniform_(self.weight, gain=1 / lr_mult)

    def forward(self, x):
        b = self.bias * self.lr_mult if self.bias is not None else None
        return F.linear(x, self.weight * self.lr_mult, b)


class PatchEmbed(nn.Module):
    """timm PatchEmbed equivalent: conv(k=p, s=p) -> [B, T, C]. Key: `proj`."""

    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


def _rotate_half(x):
    x = x.unflatten(-1, (-1, 2))
    x1, x2 = x.unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class VisionRotaryEmbedding(nn.Module):
    """2D RoPE (EVA-02 `VisionRotaryEmbeddingFast`): rotates the last L*L tokens (a [cls] token is left alone)."""

    def __init__(self, dim, pt_seq_len, theta=10000.0):
        super().__init__()
        self.pt_seq_len = pt_seq_len
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
        t = torch.arange(pt_seq_len).float()
        freqs = torch.einsum("i,f->if", t, freqs).repeat_interleave(2, dim=-1)  # [L, dim]
        L = pt_seq_len
        freqs = torch.cat([freqs[:, None, :].expand(L, L, -1), freqs[None, :, :].expand(L, L, -1)], dim=-1)
        freqs = freqs.reshape(L * L, -1)
        self.register_buffer("freqs_cos", freqs.cos())
        self.register_buffer("freqs_sin", freqs.sin())

    def forward(self, t):  # t: [B, H, T, head_dim]
        n = self.pt_seq_len ** 2
        sp = t[:, :, -n:]
        sp = sp * self.freqs_cos.to(t.dtype) + _rotate_half(sp) * self.freqs_sin.to(t.dtype)
        return torch.cat([t[:, :, :-n], sp], dim=2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, qk_norm=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.fused = True  # False -> explicit softmax(QK^T)V (supports double backward, e.g. exact R1)

    def forward(self, x, rope=None, return_attention=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = rope(q), rope(k)
        if return_attention or not self.fused:
            attn = ((q * self.head_dim ** -0.5) @ k.transpose(-2, -1)).softmax(-1)
            x = attn @ v
        else:
            attn = None
            x = F.scaled_dot_product_attention(q, k, v)
        x = self.proj(x.transpose(1, 2).reshape(B, T, C))
        return (x, attn) if return_attention else x


class SwiGLUFFN(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    grid = np.meshgrid(np.arange(grid_size, dtype=np.float32), np.arange(grid_size, dtype=np.float32))
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])

    def one_d(dim, pos):
        omega = 1.0 / 10000 ** (np.arange(dim // 2, dtype=np.float64) / (dim / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    return np.concatenate([one_d(embed_dim // 2, grid[0]), one_d(embed_dim // 2, grid[1])], axis=1)


def _xavier_init(module):
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.xavier_uniform_(module.weight.view(module.weight.shape[0], -1))
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ---------------------------------------------------------------------------- generator


class LabelEmbedder(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes, dim)

    def forward(self, y):
        return self.embedding_table(y)


class GATBlock(nn.Module):
    def __init__(self, hidden, w_dim, num_heads, mlp_ratio=4.0, qk_norm=True):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden, num_heads, qkv_bias=True, qk_norm=qk_norm)
        self.norm2 = nn.RMSNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLUFFN(hidden, int(2 / 3 * int(hidden * mlp_ratio)))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(w_dim, 4 * hidden))

    def forward(self, x, w, rope=None):
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(w).chunk(4, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), scale_msa), rope=rope)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden, w_dim, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.RMSNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(w_dim, hidden))

    def forward(self, x, w):
        return self.linear(modulate(self.norm_final(x), self.adaLN_modulation(w)))


class GATGenerator(nn.Module):
    def __init__(self, size="S", patch_size=2, input_size=32, in_channels=4, latent_size=64, num_classes=1000,
                 mlp_ratio=4.0, qk_norm=True, depth=None, hidden_size=None, num_heads=None, img_resolution=None,
                 grad_checkpointing=False, **_unused):
        super().__init__()
        d, h, nh = SIZES[size] if size else (None, None, None)
        self.depth, self.hidden_size, self.num_heads = depth or d, hidden_size or h, num_heads or nh
        self.input_size, self.patch_size, self.in_channels = input_size, patch_size, in_channels
        self.out_channels = in_channels
        self.latent_size, self.num_classes = latent_size, num_classes
        self.grad_checkpointing = grad_checkpointing
        # ganplay family interface (G(z, c) -> sample; here the sample is an SD-VAE latent)
        self.z_dim, self.c_dim = latent_size, num_classes
        self.img_resolution = img_resolution or input_size * 8
        self.img_channels = 3
        H, w_dim = self.hidden_size, self.hidden_size

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, H)  # unused (x * 0), kept for keys
        self.y_embedder = LabelEmbedder(num_classes, latent_size)
        L = input_size // patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, L * L, H), requires_grad=False)
        self.feat_rope = VisionRotaryEmbedding(H // self.num_heads // 2, L)
        self.latent_embedder = nn.Sequential(EqualLinear(latent_size * 2, w_dim, lr_mult=0.01), nn.SiLU(),
                                             EqualLinear(w_dim, w_dim, lr_mult=0.01))
        every = self.depth // 4
        self.rgb_indice = [(i + 1) * every - 1 for i in range(self.depth // every)]
        self.blocks = nn.ModuleList([GATBlock(H, w_dim, self.num_heads, mlp_ratio, qk_norm)
                                     for _ in range(self.depth)])
        self.final_layers = nn.ModuleList([FinalLayer(H, w_dim, patch_size, self.out_channels)
                                           for _ in self.rgb_indice])
        self.w_avg_beta = 0.995
        self.register_buffer("w_avg", torch.zeros([num_classes, w_dim]))
        self.initialize_weights()

    def initialize_weights(self):
        latent = [m for m in self.latent_embedder if isinstance(m, EqualLinear)]
        saved = [(m.weight.detach().clone(), m.bias.detach().clone()) for m in latent]
        self.apply(_xavier_init)
        for m, (w, b) in zip(latent, saved):  # EqualLinear keeps its own (lr-scaled) init
            m.weight.data.copy_(w)
            m.bias.data.copy_(b)
        self.pos_embed.data.copy_(torch.from_numpy(
            get_2d_sincos_pos_embed(self.hidden_size, self.input_size // self.patch_size)).float()[None])
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        for blk in list(self.blocks) + list(self.final_layers):
            nn.init.xavier_uniform_(blk.adaLN_modulation[-1].weight, gain=0.1)
            nn.init.zeros_(blk.adaLN_modulation[-1].bias)

    def unpatchify(self, x):
        p, c = self.patch_size, self.out_channels
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(x.shape[0], h, w, p, p, c)
        return torch.einsum("nhwpqc->nchpwq", x).reshape(x.shape[0], c, h * p, w * p)

    def _labels(self, c):
        if c.dtype in (torch.int64, torch.int32) and c.ndim == 1:
            return c.long()
        return c.argmax(dim=1)  # one-hot (ganplay convention) -> index

    def mapping(self, z, y_idx, truncation_psi=0.0, update_ema=False):
        """z [B, latent_size], y_idx [B] -> w [B, hidden]. truncation_psi: 0 = none, 1 = class mean (official)."""
        y = self.y_embedder(y_idx)
        w = self.latent_embedder(torch.cat([normalize_2nd_moment(y), normalize_2nd_moment(z)], dim=1))
        if update_ema and self.w_avg_beta is not None:
            with torch.no_grad():
                for label in y_idx.unique():
                    m = y_idx == label
                    self.w_avg[label].copy_(w[m].detach().mean(0).float().lerp(self.w_avg[label],
                                                                               self.w_avg_beta))
        if truncation_psi:
            w = w.lerp(self.w_avg[y_idx].to(w.dtype), truncation_psi)
        return w

    def synthesis(self, w, multiscale=False):
        B = w.shape[0]
        x = self.pos_embed.to(w.dtype).expand(B, -1, -1)
        feats = {}
        for i, blk in enumerate(self.blocks):
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, w, self.feat_rope, use_reentrant=False)
            else:
                x = blk(x, w, self.feat_rope)
            if i in self.rgb_indice:
                feats[i] = x
        outs, acc = [], 0
        for i, fl in zip(self.rgb_indice, self.final_layers):
            acc = acc + self.unpatchify(fl(feats[i], w))
            outs.append(acc)
        return torch.stack(outs, 0) if multiscale else outs[-1]

    def forward(self, z, c, truncation_psi=0.0, multiscale=False, update_ema=False, guidance_scale=1.0, **_unused):
        """z [B, latent_size]; c one-hot [B, num_classes] or class ids [B] -> latent [B, 4, 32, 32]
        (or [4, B, 4, 32, 32] MNG stack with multiscale=True)."""
        y_idx = self._labels(c)
        w = self.mapping(z, y_idx, truncation_psi, update_ema)
        if guidance_scale != 1.0:  # official "CFG" for GANs: extrapolate away from the class-averaged w
            ids = torch.arange(self.num_classes, device=z.device)
            y_all = self.y_embedder(ids)[None].expand(z.shape[0], -1, -1)
            z_all = z[:, None].expand(-1, self.num_classes, -1)
            # NB: the official code normalizes over dim=1 (the class axis) here; kept for identical outputs.
            w_null = self.latent_embedder(torch.cat([normalize_2nd_moment(y_all, dim=1),
                                                     normalize_2nd_moment(z_all, dim=1)], -1)).mean(1).detach()
            w = w_null + guidance_scale * (w - w_null)
        return self.synthesis(w, multiscale)


# ---------------------------------------------------------------------------- discriminator


class DLabelEmbedder(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes, dim)
        self.latent_embedder = nn.Sequential(EqualLinear(dim, dim, lr_mult=0.01), nn.SiLU(),
                                             EqualLinear(dim, dim, lr_mult=0.01))

    def forward(self, y):
        return self.latent_embedder(self.embedding_table(y))


class TransformerBlock(nn.Module):
    def __init__(self, hidden, num_heads, mlp_ratio=4.0, layerscale=0.1, qk_norm=True):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden, eps=1e-6)
        self.attn = Attention(hidden, num_heads, qkv_bias=True, qk_norm=qk_norm)
        self.norm2 = nn.RMSNorm(hidden, eps=1e-6)
        self.mlp = SwiGLUFFN(hidden, int(2 / 3 * int(hidden * mlp_ratio)))
        self.ls_attn = nn.Parameter(torch.ones(hidden) * layerscale)
        self.ls_mlp = nn.Parameter(torch.ones(hidden) * layerscale)

    def forward(self, x, rope=None):
        x = x + self.attn(self.norm1(x), rope=rope) * self.ls_attn
        return x + self.mlp(self.norm2(x)) * self.ls_mlp


class GATDiscriminator(nn.Module):
    def __init__(self, size="S", patch_size=2, input_size=32, in_channels=4, num_scales=4, num_classes=1000,
                 mlp_ratio=4.0, qk_norm=True, cmap_dim=2048, z_dim=0, projector_dim=2048, depth=None,
                 hidden_size=None, num_heads=None, img_resolution=None, grad_checkpointing=False, **_unused):
        super().__init__()
        d, h, nh = SIZES[size] if size else (None, None, None)
        self.depth, self.hidden_size, self.num_heads = depth or d, hidden_size or h, num_heads or nh
        self.input_size, self.patch_size, self.in_channels = input_size, patch_size, in_channels
        self.num_scales, self.num_classes, self.c_dim = num_scales, num_classes, num_classes
        self.img_resolution = img_resolution or input_size * 8
        self.grad_checkpointing = grad_checkpointing
        H = self.hidden_size
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels * num_scales, H)
        self.y_embedder = DLabelEmbedder(num_classes, cmap_dim)
        L = input_size // patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, L * L, H), requires_grad=False)
        self.blocks = nn.ModuleList([TransformerBlock(H, self.num_heads, mlp_ratio, 0.1, qk_norm)
                                     for _ in range(self.depth)])
        self.final_layer = nn.Sequential(nn.RMSNorm(H, eps=1e-6), nn.Linear(H, cmap_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, H) * 0.02)
        self.z_dim = z_dim
        if z_dim > 0:  # DINOv2 alignment head (REPA-style), official name `proj`
            self.proj = nn.Sequential(nn.Linear(H, projector_dim), nn.SiLU(), nn.Linear(projector_dim, projector_dim),
                                      nn.SiLU(), nn.Linear(projector_dim, z_dim))
        self.feat_rope = VisionRotaryEmbedding(H // self.num_heads // 2, L)
        self.initialize_weights()

    def initialize_weights(self):
        latent = [m for m in self.y_embedder.latent_embedder if isinstance(m, EqualLinear)]
        saved = [(m.weight.detach().clone(), m.bias.detach().clone()) for m in latent]
        self.apply(_xavier_init)
        for m, (w, b) in zip(latent, saved):
            m.weight.data.copy_(w)
            m.bias.data.copy_(b)
        self.pos_embed.data.copy_(torch.from_numpy(
            get_2d_sincos_pos_embed(self.hidden_size, self.input_size // self.patch_size)).float()[None])
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

    def _labels(self, c):
        if c.dtype in (torch.int64, torch.int32) and c.ndim == 1:
            return c.long()
        return c.argmax(dim=1)

    def forward(self, xs, c, return_feats=False):
        """xs: [num_scales, B, 4, H, W] MNG stack (or [B, 4*num_scales, H, W]); c: one-hot or ids -> logits [B]."""
        if xs.ndim == 5:
            xs = torch.cat(list(xs), dim=1)
        y = self.y_embedder(self._labels(c))
        x = self.x_embedder(xs) + self.pos_embed.to(xs.dtype)
        x = torch.cat([self.cls_token.to(x.dtype).expand(x.shape[0], -1, -1), x], dim=1)
        for blk in self.blocks:
            if self.grad_checkpointing and torch.is_grad_enabled():
                x = checkpoint(blk, x, self.feat_rope, use_reentrant=False)
            else:
                x = blk(x, self.feat_rope)
        logit = (self.final_layer(x[:, 0]) * y).sum(-1)
        if return_feats:
            feats = None
            if self.z_dim > 0:
                feats = (self.proj(x[:, :1]), self.proj(x[:, 1:]))
            return logit, feats
        return logit

    def blocks_input_to_output(self):  # FreezeD handles
        return ["x_embedder"] + [f"blocks.{i}" for i in range(self.depth)]


# ganplay family aliases
Generator = GATGenerator
Discriminator = GATDiscriminator


class PixelGenerator(nn.Module):
    """GAT generator + SD-VAE decoder -> the ganplay G(z, c) -> image [-1, 1] interface (sample / fid).

    truncation_psi follows the StyleGAN convention here (1 = none, 0 = class mean); GAT's own is 1 - psi.
    """

    def __init__(self, G: GATGenerator, codec, dtype=None):
        super().__init__()
        self.G, self.codec = G, codec
        self.z_dim, self.c_dim = G.z_dim, G.c_dim
        self.img_resolution, self.img_channels = G.img_resolution, 3
        self.dtype = dtype

    @torch.no_grad()
    def forward(self, z, c, truncation_psi=1.0, **_unused):
        ctx = torch.autocast("cuda", dtype=self.dtype) if self.dtype and z.is_cuda else torch.autocast(
            "cpu", enabled=False)
        with ctx:
            lat = self.G(z, c, truncation_psi=1.0 - truncation_psi)
        return self.codec.decode(lat.float())


def preset(resolution: int = 256, size: str = "S", patch: int = 2, c_dim: int = 0, d_size: str | None = None):
    """(G_kwargs, D_kwargs) for GAT-<size>/<patch> at `resolution` px (latent = resolution / 8)."""
    if "/" in size:
        size, patch = size.split("/")
        patch = int(patch)
    size = size.upper()
    if size not in SIZES:
        raise KeyError(f"GAT size '{size}' (choose {list(SIZES)})")
    nc = max(c_dim, 1)
    G = dict(size=size, patch_size=patch, input_size=resolution // 8, num_classes=nc, img_resolution=resolution)
    D = dict(size=(d_size or size).upper(), patch_size=patch, input_size=resolution // 8, num_classes=nc,
             img_resolution=resolution)
    return G, D


# ---------------------------------------------------------------------------- official checkpoints


def _infer_kwargs(sd: dict, is_g: bool) -> dict:
    """Constructor kwargs from tensor shapes of an official state dict."""
    depth = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    H = sd["pos_embed"].shape[-1]
    L = int(round(math.sqrt(sd["pos_embed"].shape[1])))
    pw = sd["x_embedder.proj.weight"]
    patch = pw.shape[-1]
    head_dim = sd["blocks.0.attn.q_norm.weight"].shape[0] if "blocks.0.attn.q_norm.weight" in sd else None
    num_heads = H // head_dim if head_dim else next(nh for d, h, nh in SIZES.values() if h == H)
    kw = dict(size=None, depth=depth, hidden_size=H, num_heads=num_heads, patch_size=patch, input_size=L * patch,
              num_classes=sd["y_embedder.embedding_table.weight"].shape[0],
              qk_norm="blocks.0.attn.q_norm.weight" in sd, img_resolution=L * patch * 8)
    for name, (d, h, nh) in SIZES.items():
        if (d, h) == (depth, H):
            kw.update(size=name, depth=None, hidden_size=None, num_heads=None)
    if is_g:
        kw.update(in_channels=pw.shape[1], latent_size=sd["y_embedder.embedding_table.weight"].shape[1])
    else:
        kw.update(in_channels=4, num_scales=pw.shape[1] // 4, cmap_dim=sd["final_layer.1.weight"].shape[0],
                  z_dim=sd["proj.4.weight"].shape[0] if "proj.4.weight" in sd else 0,
                  projector_dim=sd["proj.0.weight"].shape[0] if "proj.0.weight" in sd else 2048)
    return kw


def _clean(sd: dict, encoder_depth: int | None = None) -> dict:
    sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    if encoder_depth is not None and any("decoder_blocks" in k for k in sd):  # legacy split-block checkpoints
        out = {}
        for k, v in sd.items():
            if "decoder_blocks" in k:
                p = k.split(".")
                p[0], p[1] = "blocks", str(int(p[1]) + encoder_depth)
                k = ".".join(p)
            out[k] = v
        sd = out
    return sd


def is_official(ckpt: dict) -> bool:
    return isinstance(ckpt, dict) and "family" not in ckpt and ("ema" in ckpt or "generator" in ckpt) and \
        any(k.endswith("latent_embedder.0.weight") for k in (ckpt.get("ema") or ckpt.get("generator")))


def load_official(ckpt: dict):
    """Official GAT checkpoint dict -> (G_kwargs, D_kwargs, G, D, G_ema) (D may be None)."""
    g_sd = _clean(ckpt.get("generator") or ckpt["ema"])
    e_sd = _clean(ckpt.get("ema") or ckpt["generator"])
    G_kwargs = _infer_kwargs(e_sd, True)
    G, G_ema = GATGenerator(**G_kwargs), GATGenerator(**G_kwargs)
    G.load_state_dict(g_sd, strict=True)
    G_ema.load_state_dict(e_sd, strict=True)
    D_kwargs, D = {}, None
    if "discriminator" in ckpt:
        d_sd = _clean(ckpt["discriminator"])
        D_kwargs = _infer_kwargs(d_sd, False)
        D = GATDiscriminator(**D_kwargs)
        D.load_state_dict(d_sd, strict=True)
    return G_kwargs, D_kwargs, G, D, G_ema


@torch.no_grad()
def adapt_classes(G, D, G_kwargs, D_kwargs, num_classes: int, verbose=True):
    """Replace the class embeddings (e.g. ImageNet-1000 -> your 38 classes); everything else is kept.

    New G / D class embeddings start at the mean of the old ones (+ small noise) so each new class begins
    as an "average class" and the class-mean w_avg used by truncation starts from the global mean.
    """
    import copy
    G_kwargs, D_kwargs = copy.deepcopy(G_kwargs), copy.deepcopy(D_kwargs)

    def new_table(old: nn.Embedding):
        w = old.weight
        t = nn.Embedding(num_classes, w.shape[1]).to(w.device, w.dtype)
        t.weight.copy_(w.mean(0, keepdim=True) + torch.randn_like(t.weight) * w.std() * 0.1)
        return t

    for net, kw in ((G, G_kwargs), (D, D_kwargs)):
        if net is None:
            continue
        net.y_embedder.embedding_table = new_table(net.y_embedder.embedding_table)
        net.num_classes = net.c_dim = num_classes
        kw["num_classes"] = num_classes
        if isinstance(net, GATGenerator):
            net.w_avg = net.w_avg.mean(0, keepdim=True).repeat(num_classes, 1)
    if verbose:
        print(f"  class embeddings re-initialised for {num_classes} classes (G and D)")
    return G_kwargs, D_kwargs
