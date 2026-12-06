"""Inception-v3 (TF 2015-12-05 graph) used for FID, re-implemented natively.

Weight names match NVIDIA's `inception-2015-12-05.pkl` (the network every StyleGAN paper
uses for FID), so we read its weights with `ganplay.legacy` and never execute its
embedded source. Features = 2048-d pool3 activations.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv(nn.Module):  # conv -> frozen batch-norm (beta only) -> relu
    def __init__(self, cin, cout, kh, kw, stride=1, padding=0):
        super().__init__()
        self.stride, self.padding = stride, padding
        self.weight = nn.Parameter(torch.zeros(cout, cin, kh, kw))
        self.beta = nn.Parameter(torch.zeros(cout))
        self.mean = nn.Parameter(torch.zeros(cout))
        self.var = nn.Parameter(torch.zeros(cout))

    def forward(self, x):
        x = F.conv2d(x, self.weight, stride=self.stride, padding=self.padding)
        return F.relu(F.batch_norm(x, self.mean, self.var, bias=self.beta, eps=1e-3))


def _seq(*items):
    return nn.Sequential(OrderedDict(items))


def _avgpool():
    return nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)


class _Cat(nn.Module):
    branches: list[str] = []

    def forward(self, x):
        return torch.cat([getattr(self, b)(x) for b in self.branches], dim=1)


class InceptionA(_Cat):
    branches = ["conv", "tower", "tower_1", "tower_2"]

    def __init__(self, cin, tmp):
        super().__init__()
        self.conv = Conv(cin, 64, 1, 1)
        self.tower = _seq(("conv", Conv(cin, 48, 1, 1)), ("conv_1", Conv(48, 64, 5, 5, padding=2)))
        self.tower_1 = _seq(("conv", Conv(cin, 64, 1, 1)), ("conv_1", Conv(64, 96, 3, 3, padding=1)),
                            ("conv_2", Conv(96, 96, 3, 3, padding=1)))
        self.tower_2 = _seq(("pool", _avgpool()), ("conv", Conv(cin, tmp, 1, 1)))


class InceptionB(_Cat):
    branches = ["conv", "tower", "pool"]

    def __init__(self, cin):
        super().__init__()
        self.conv = Conv(cin, 384, 3, 3, stride=2)
        self.tower = _seq(("conv", Conv(cin, 64, 1, 1)), ("conv_1", Conv(64, 96, 3, 3, padding=1)),
                          ("conv_2", Conv(96, 96, 3, 3, stride=2)))
        self.pool = nn.MaxPool2d(3, stride=2)


class InceptionC(_Cat):
    branches = ["conv", "tower", "tower_1", "tower_2"]

    def __init__(self, cin, t):
        super().__init__()
        self.conv = Conv(cin, 192, 1, 1)
        self.tower = _seq(("conv", Conv(cin, t, 1, 1)), ("conv_1", Conv(t, t, 1, 7, padding=[0, 3])),
                          ("conv_2", Conv(t, 192, 7, 1, padding=[3, 0])))
        self.tower_1 = _seq(("conv", Conv(cin, t, 1, 1)), ("conv_1", Conv(t, t, 7, 1, padding=[3, 0])),
                            ("conv_2", Conv(t, t, 1, 7, padding=[0, 3])), ("conv_3", Conv(t, t, 7, 1, padding=[3, 0])),
                            ("conv_4", Conv(t, 192, 1, 7, padding=[0, 3])))
        self.tower_2 = _seq(("pool", _avgpool()), ("conv", Conv(cin, 192, 1, 1)))


class InceptionD(_Cat):
    branches = ["tower", "tower_1", "pool"]

    def __init__(self, cin):
        super().__init__()
        self.tower = _seq(("conv", Conv(cin, 192, 1, 1)), ("conv_1", Conv(192, 320, 3, 3, stride=2)))
        self.tower_1 = _seq(("conv", Conv(cin, 192, 1, 1)), ("conv_1", Conv(192, 192, 1, 7, padding=[0, 3])),
                            ("conv_2", Conv(192, 192, 7, 1, padding=[3, 0])),
                            ("conv_3", Conv(192, 192, 3, 3, stride=2)))
        self.pool = nn.MaxPool2d(3, stride=2)


class InceptionE(nn.Module):
    def __init__(self, cin, use_avg_pool):
        super().__init__()
        self.conv = Conv(cin, 320, 1, 1)
        self.tower_conv = Conv(cin, 384, 1, 1)
        self.tower_mixed_conv = Conv(384, 384, 1, 3, padding=[0, 1])
        self.tower_mixed_conv_1 = Conv(384, 384, 3, 1, padding=[1, 0])
        self.tower_1_conv = Conv(cin, 448, 1, 1)
        self.tower_1_conv_1 = Conv(448, 384, 3, 3, padding=1)
        self.tower_1_mixed_conv = Conv(384, 384, 1, 3, padding=[0, 1])
        self.tower_1_mixed_conv_1 = Conv(384, 384, 3, 1, padding=[1, 0])
        self.tower_2_pool = _avgpool() if use_avg_pool else nn.MaxPool2d(3, stride=1, padding=1)
        self.tower_2_conv = Conv(cin, 192, 1, 1)

    def forward(self, x):
        a = self.tower_conv(x)
        b = self.tower_1_conv_1(self.tower_1_conv(x))
        return torch.cat([self.conv(x), self.tower_mixed_conv(a), self.tower_mixed_conv_1(a),
                          self.tower_1_mixed_conv(b), self.tower_1_mixed_conv_1(b),
                          self.tower_2_conv(self.tower_2_pool(x))], dim=1)


class InceptionV3(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = _seq(
            ("conv", Conv(3, 32, 3, 3, stride=2)), ("conv_1", Conv(32, 32, 3, 3)),
            ("conv_2", Conv(32, 64, 3, 3, padding=1)), ("pool0", nn.MaxPool2d(3, stride=2)),
            ("conv_3", Conv(64, 80, 1, 1)), ("conv_4", Conv(80, 192, 3, 3)), ("pool1", nn.MaxPool2d(3, stride=2)),
            ("mixed", InceptionA(192, 32)), ("mixed_1", InceptionA(256, 64)), ("mixed_2", InceptionA(288, 64)),
            ("mixed_3", InceptionB(288)),
            ("mixed_4", InceptionC(768, 128)), ("mixed_5", InceptionC(768, 160)),
            ("mixed_6", InceptionC(768, 160)), ("mixed_7", InceptionC(768, 192)),
            ("mixed_8", InceptionD(768)),
            ("mixed_9", InceptionE(1280, True)), ("mixed_10", InceptionE(2048, False)),
            ("pool2", nn.AvgPool2d(8)),
        )
        self.output = nn.Linear(2048, 1008)

    def forward(self, img_uint8):
        """uint8-range NCHW images (any size) -> 2048-d features."""
        B, C, H, W = img_uint8.shape
        x = img_uint8.to(torch.float32)
        # Emulate tf.image.resize_bilinear(x, [299, 299]) including its pixel alignment.
        theta = torch.eye(2, 3, device=x.device)
        theta[0, 2] += theta[0, 0] / W - theta[0, 0] / 299
        theta[1, 2] += theta[1, 1] / H - theta[1, 1] / 299
        grid = F.affine_grid(theta.unsqueeze(0).repeat(B, 1, 1), [B, C, 299, 299], align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        x = (x - 128) / 128
        return self.layers(x).reshape(-1, 2048)
