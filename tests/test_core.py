"""Fast CPU tests. Run: python -m pytest -q"""
import os

import numpy as np
import pytest
import torch
from PIL import Image

from ganplay import checkpoint
from ganplay.data import ImageDataset
from ganplay.data.augment import Augment
from ganplay.data.prepare import prepare
from ganplay.models import build, preset
from ganplay.training.losses import build_loss
from ganplay.training.transfer import apply_freezing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tiny(family, res=32, c_dim=0):
    name = "small" if family == "stylegan2" else "tiny"
    G_kwargs, D_kwargs = preset(family, res, name, c_dim=c_dim)
    G, D = build(family, G_kwargs, D_kwargs)
    return G, D, G_kwargs, D_kwargs


@pytest.mark.parametrize("family", ["stylegan2", "r3gan"])
@pytest.mark.parametrize("c_dim", [0, 5])
def test_forward_shapes(family, c_dim):
    G, D, *_ = _tiny(family, 32, c_dim)
    z = torch.randn(4, G.z_dim)
    c = torch.eye(5)[torch.randint(5, (4,))] if c_dim else torch.zeros(4, 0)
    img = G(z, c)
    assert img.shape == (4, 3, 32, 32)
    assert D(img, c).shape == (4,)


def test_stylegan2_fused_equals_unfused():
    torch.manual_seed(0)
    G, *_ = _tiny("stylegan2", 32)
    z = torch.randn(2, G.z_dim)
    a = G(z, None, noise_mode="const", fused_modconv=True)
    b = G(z, None, noise_mode="const", fused_modconv=False)
    assert torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("family", ["stylegan2", "r3gan"])
def test_loss_steps_backprop(family):
    G, D, *_ = _tiny(family, 32)
    loss = build_loss(family, G, D, Augment(mode="diffaug"))
    real = torch.rand(4, 3, 32, 32) * 2 - 1
    c = torch.zeros(4, 0)
    z = torch.randn(4, G.z_dim)
    ld, stats, _ = loss.d_step(real, c, z, c, gamma=1.0, do_reg=True)
    ld.backward()
    assert "D/r1" in stats and all(p.grad is not None for p in D.parameters() if p.requires_grad)
    lg, _ = loss.g_step(real, c, z, c)
    lg.backward()


def test_freezing():
    G, D, *_ = _tiny("stylegan2", 32)
    s = apply_freezing("stylegan2", G, D, freeze_d=2, freeze_g_mapping=True, freeze_g_blocks=1, verbose=False)
    assert s["D_trainable"] < s["D_total"] and s["G_trainable"] < s["G_total"]
    assert not any(p.requires_grad for p in G.mapping.parameters())
    assert not any(p.requires_grad for p in D.b32.parameters())


def test_checkpoint_roundtrip(tmp_path):
    G, D, gk, dk = _tiny("r3gan", 32)
    p = str(tmp_path / "x.pt")
    checkpoint.save(p, "r3gan", G, D, G, gk, dk, cur_nimg=123)
    L = checkpoint.load(p)
    z = torch.randn(2, G.z_dim)
    assert L.cur_nimg == 123 and torch.allclose(L.G_ema(z), G(z))


def test_ada_adjusts_p():
    aug = Augment(mode="ada", p=0.0, target=0.6, ada_kimg=1, interval=1)
    aug.accumulate(torch.ones(16))  # D very confident on reals -> overfitting -> increase p
    aug.update(batch_size=16)
    assert aug.p > 0
    x = torch.randn(4, 3, 16, 16, requires_grad=True)
    aug(x).sum().backward()
    assert x.grad is not None


def test_prepare_and_dataset(tmp_path):
    for cls in ("cats", "dogs"):
        os.makedirs(tmp_path / "raw" / cls)
        for i in range(3):
            arr = (np.random.rand(40, 50, 3) * 255).astype(np.uint8)
            Image.fromarray(arr).save(tmp_path / "raw" / cls / f"{i}.png")
    z = prepare(str(tmp_path / "raw"), str(tmp_path / "d.zip"), 32, labels="subdirs")
    ds = ImageDataset(z, xflip=True)
    img, c = ds[7]
    assert len(ds) == 12 and ds.resolution == 32 and ds.c_dim == 2
    assert img.shape == (3, 32, 32) and img.dtype == torch.uint8 and c.sum() == 1


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "checkpoints", "stylegan2-ffhq-256.pkl")),
                    reason="pretrained pickle not downloaded")
def test_load_official_stylegan2():
    L = checkpoint.load(os.path.join(ROOT, "checkpoints", "stylegan2-ffhq-256.pkl"))
    assert L.family == "stylegan2" and L.G_ema.img_resolution == 256 and L.D is not None


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "checkpoints", "r3gan-ffhq-64.pkl")),
                    reason="pretrained pickle not downloaded")
def test_load_official_r3gan():
    L = checkpoint.load(os.path.join(ROOT, "checkpoints", "r3gan-ffhq-64.pkl"))
    with torch.no_grad():
        img = L.G_ema(torch.randn(2, L.G_ema.z_dim))
    assert L.family == "r3gan" and img.shape == (2, 3, 64, 64) and img.abs().max() < 5
