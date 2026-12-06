"""R3GAN: "The GAN is dead; long live the GAN! A Modern GAN Baseline" (Huang et al., NeurIPS 2024).

A minimalist GAN with no tricks: ConvNeXt-style grouped-conv residual blocks,
no normalization, fix-up init, bilinear resampling, and a well-behaved loss
(relativistic pairing GAN + R1 + R2). See `ganplay/training/losses.py`.

    G: z(+c) -> GenerativeBasis(4x4) -> [ResBlock x N] -> Upsample -> ... -> 1x1 conv -> RGB
    D: RGB -> 1x1 conv -> [ResBlock x N] -> Downsample -> ... -> DiscriminativeBasis(4x4) -> logit

Module names follow the official code (brownvc/R3GAN `R3GAN/Networks.py`).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ops import downsample2d, setup_filter, upsample2d


def msr_init(layer: nn.Module, activation_gain: float = 1.0) -> nn.Module:
    fan_in = layer.weight.data.size(1) * layer.weight.data[0][0].numel()
    layer.weight.data.normal_(0, activation_gain / math.sqrt(fan_in))
    if layer.bias is not None:
        layer.bias.data.zero_()
    return layer


class BiasedActivation(nn.Module):
    # Gain is only used for weight *initialization* (variance preservation), never applied at runtime.
    Gain = math.sqrt(2 / (1 + 0.2 ** 2))

    def __init__(self, channels):
        super().__init__()
        self.Bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        b = self.Bias.to(x.dtype)
        b = b.view(1, -1, 1, 1) if x.ndim > 2 else b.view(1, -1)
        return F.leaky_relu(x + b, 0.2)


class Convolution(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, groups=1, activation_gain=1.0):
        super().__init__()
        self.Layer = msr_init(nn.Conv2d(in_ch, out_ch, kernel_size, stride=1, padding=(kernel_size - 1) // 2,
                                        groups=groups, bias=False), activation_gain)

    def forward(self, x):
        return F.conv2d(x, self.Layer.weight.to(x.dtype), padding=self.Layer.padding, groups=self.Layer.groups)


class ResidualBlock(nn.Module):
    """1x1 expand -> grouped kxk -> 1x1 project (zero-init) with residual add."""

    def __init__(self, channels, cardinality, expansion, kernel_size, variance_scaling):
        super().__init__()
        n_linear = 3
        expanded = channels * expansion
        gain = BiasedActivation.Gain * variance_scaling ** (-1 / (2 * n_linear - 2))
        self.LinearLayer1 = Convolution(channels, expanded, 1, activation_gain=gain)
        self.LinearLayer2 = Convolution(expanded, expanded, kernel_size, groups=cardinality, activation_gain=gain)
        self.LinearLayer3 = Convolution(expanded, channels, 1, activation_gain=0)
        self.NonLinearity1 = BiasedActivation(expanded)
        self.NonLinearity2 = BiasedActivation(expanded)

    def forward(self, x):
        y = self.LinearLayer1(x)
        y = self.LinearLayer2(self.NonLinearity1(y))
        y = self.LinearLayer3(self.NonLinearity2(y))
        return x + y


def lowpass_kernel(weights):
    """Official R3GAN convention: kernel = outer(w * [1,1]) normalized, so [1,2,1] -> 4x4 [1,3,3,1]."""
    k = np.convolve(list(weights), [1, 1])
    return setup_filter(k.tolist())


class InterpolativeUpsampler(nn.Module):
    def __init__(self, filt):
        super().__init__()
        self.register_buffer("Kernel", lowpass_kernel(filt))

    def forward(self, x):
        return upsample2d(x, self.Kernel.to(x.dtype))


class InterpolativeDownsampler(nn.Module):
    def __init__(self, filt):
        super().__init__()
        self.register_buffer("Kernel", lowpass_kernel(filt))

    def forward(self, x):
        return downsample2d(x, self.Kernel.to(x.dtype))


class UpsampleLayer(nn.Module):
    def __init__(self, in_ch, out_ch, filt):
        super().__init__()
        self.Resampler = InterpolativeUpsampler(filt)
        if in_ch != out_ch:
            self.LinearLayer = Convolution(in_ch, out_ch, 1)

    def forward(self, x):
        x = self.LinearLayer(x) if hasattr(self, "LinearLayer") else x
        return self.Resampler(x)


class DownsampleLayer(nn.Module):
    def __init__(self, in_ch, out_ch, filt):
        super().__init__()
        self.Resampler = InterpolativeDownsampler(filt)
        if in_ch != out_ch:
            self.LinearLayer = Convolution(in_ch, out_ch, 1)

    def forward(self, x):
        x = self.Resampler(x)
        return self.LinearLayer(x) if hasattr(self, "LinearLayer") else x


class GenerativeBasis(nn.Module):
    """Learned 4x4 basis, scaled per-channel by a linear projection of z."""

    def __init__(self, in_dim, out_ch):
        super().__init__()
        self.Basis = nn.Parameter(torch.empty(out_ch, 4, 4).normal_(0, 1))
        self.LinearLayer = msr_init(nn.Linear(in_dim, out_ch, bias=False))

    def forward(self, x):
        return self.Basis.view(1, -1, 4, 4) * self.LinearLayer(x).view(x.shape[0], -1, 1, 1)


class DiscriminativeBasis(nn.Module):
    """Depthwise 4x4 conv (collapses 4x4 -> 1x1) followed by a linear head."""

    def __init__(self, in_ch, out_dim):
        super().__init__()
        self.Basis = msr_init(nn.Conv2d(in_ch, in_ch, kernel_size=4, stride=1, padding=0, groups=in_ch, bias=False))
        self.LinearLayer = msr_init(nn.Linear(in_ch, out_dim, bias=False))

    def forward(self, x):
        return self.LinearLayer(self.Basis(x).view(x.shape[0], -1))


class GeneratorStage(nn.Module):
    def __init__(self, in_ch, out_ch, cardinality, n_blocks, expansion, kernel_size, variance_scaling, filt=None):
        super().__init__()
        first = GenerativeBasis(in_ch, out_ch) if filt is None else UpsampleLayer(in_ch, out_ch, filt)
        self.Layers = nn.ModuleList([first] + [ResidualBlock(out_ch, cardinality, expansion, kernel_size,
                                                             variance_scaling) for _ in range(n_blocks)])

    def forward(self, x):
        for layer in self.Layers:
            x = layer(x)
        return x


class DiscriminatorStage(nn.Module):
    def __init__(self, in_ch, out_ch, cardinality, n_blocks, expansion, kernel_size, variance_scaling, filt=None):
        super().__init__()
        last = DiscriminativeBasis(in_ch, out_ch) if filt is None else DownsampleLayer(in_ch, out_ch, filt)
        self.Layers = nn.ModuleList([ResidualBlock(in_ch, cardinality, expansion, kernel_size, variance_scaling)
                                     for _ in range(n_blocks)] + [last])

    def forward(self, x):
        for layer in self.Layers:
            x = layer(x)
        return x


class Generator(nn.Module):
    def __init__(self, z_dim=64, c_dim=0, img_resolution=64, img_channels=3, width_per_stage=None,
                 cardinality_per_stage=None, blocks_per_stage=None, expansion=2, c_embed_dim=0, kernel_size=3,
                 resample_filter=(1, 2, 1)):
        super().__init__()
        self.z_dim, self.c_dim = z_dim, c_dim
        self.img_resolution, self.img_channels = img_resolution, img_channels
        n_stages = int(math.log2(img_resolution)) - 1
        assert len(width_per_stage) == n_stages, f"need {n_stages} stages for {img_resolution}px"
        vs = sum(blocks_per_stage)
        c_embed_dim = c_embed_dim if c_dim > 0 else 0
        stages = [GeneratorStage(z_dim + c_embed_dim, width_per_stage[0], cardinality_per_stage[0],
                                 blocks_per_stage[0], expansion, kernel_size, vs)]
        stages += [GeneratorStage(width_per_stage[i], width_per_stage[i + 1], cardinality_per_stage[i + 1],
                                  blocks_per_stage[i + 1], expansion, kernel_size, vs, resample_filter)
                   for i in range(n_stages - 1)]
        self.MainLayers = nn.ModuleList(stages)
        self.AggregationLayer = Convolution(width_per_stage[-1], img_channels, 1)
        if c_dim > 0:
            self.EmbeddingLayer = msr_init(nn.Linear(c_dim, c_embed_dim, bias=False))

    def forward(self, z, c=None, **_unused):
        x = z
        if self.c_dim > 0:
            x = torch.cat([x, self.EmbeddingLayer(c)], dim=1)
        for stage in self.MainLayers:
            x = stage(x)
        return self.AggregationLayer(x)


class Discriminator(nn.Module):
    def __init__(self, c_dim=0, img_resolution=64, img_channels=3, width_per_stage=None, cardinality_per_stage=None,
                 blocks_per_stage=None, expansion=2, c_embed_dim=0, kernel_size=3, resample_filter=(1, 2, 1)):
        super().__init__()
        self.c_dim = c_dim
        self.img_resolution, self.img_channels = img_resolution, img_channels
        n = len(width_per_stage)
        vs = sum(blocks_per_stage)
        out_dim = c_embed_dim if c_dim > 0 else 1
        stages = [DiscriminatorStage(width_per_stage[i], width_per_stage[i + 1], cardinality_per_stage[i],
                                     blocks_per_stage[i], expansion, kernel_size, vs, resample_filter)
                  for i in range(n - 1)]
        stages += [DiscriminatorStage(width_per_stage[-1], out_dim, cardinality_per_stage[-1], blocks_per_stage[-1],
                                      expansion, kernel_size, vs)]
        self.ExtractionLayer = Convolution(img_channels, width_per_stage[0], 1)
        self.MainLayers = nn.ModuleList(stages)
        if c_dim > 0:
            self.EmbeddingLayer = msr_init(nn.Linear(c_dim, c_embed_dim, bias=False),
                                           activation_gain=1 / math.sqrt(c_embed_dim))

    def forward(self, img, c=None):
        x = self.ExtractionLayer(img)
        for stage in self.MainLayers:
            x = stage(x)
        if self.c_dim > 0:
            x = (x * self.EmbeddingLayer(c)).sum(dim=1, keepdim=True)
        return x.view(x.shape[0])

    def blocks_input_to_output(self):
        return ["ExtractionLayer"] + [f"MainLayers.{i}" for i in range(len(self.MainLayers))]


def preset(resolution: int, width_mult: float = 0.75, blocks: int = 2, z_dim: int = 64, c_dim: int = 0):
    """Paper-like config: width(res) = min(1024, 32768/res) * width_mult, 16-channel groups.

    width_mult=0.75 reproduces the paper's FFHQ/ImageNet widths; use 0.25 for quick experiments.
    """
    n_stages = int(math.log2(resolution)) - 1
    res_list = [4 * 2 ** i for i in range(n_stages)]
    widths = [max(16, int(min(1024, 32768 // r) * width_mult) // 16 * 16) for r in res_list]
    cards = [w // 8 for w in widths]
    blocks_list = [blocks] * n_stages
    G_kwargs = dict(z_dim=z_dim, c_dim=c_dim, img_resolution=resolution, img_channels=3, width_per_stage=widths,
                    cardinality_per_stage=cards, blocks_per_stage=blocks_list, expansion=2, c_embed_dim=z_dim)
    D_kwargs = dict(c_dim=c_dim, img_resolution=resolution, img_channels=3, width_per_stage=widths[::-1],
                    cardinality_per_stage=cards[::-1], blocks_per_stage=blocks_list[::-1], expansion=2,
                    c_embed_dim=widths[0])
    return G_kwargs, D_kwargs
