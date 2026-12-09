"""GAT port + class-conditional transfer + dataset split tests (CPU, no downloads)."""
import argparse
import os
import sys

import pytest
import torch

from ganplay.models import gat
from ganplay.training.gat_loss import GATLoss, diff_augment, mng_noise, mng_schedule

HERE = os.path.dirname(__file__)
HAS_OFFICIAL = os.path.exists(os.path.join(HERE, "..", "third_party", "GAT", "models", "generator.py"))


def tiny(num_classes=3, num_scales=4):
    kw = dict(size=None, depth=4, hidden_size=64, num_heads=4, patch_size=2, input_size=8, num_classes=num_classes)
    G = gat.GATGenerator(**kw)
    D = gat.GATDiscriminator(**kw, num_scales=num_scales, cmap_dim=32)
    return G, D, kw


@pytest.mark.skipif(not HAS_OFFICIAL, reason="third_party/GAT submodule not checked out")
@pytest.mark.parametrize("size", ["GAT-S/2", "GAT-B/4"])
def test_matches_official(size):
    sys.path.insert(0, HERE)
    from _official_gat import load
    gen, disc = load()
    torch.manual_seed(0)
    og = gen.GAT_models[size](input_size=32, num_classes=10, z_dims=[0], fused_attn=True, qk_norm=True).eval()
    od = disc.GATD_models[size](input_size=32, num_classes=10, z_dims=[0], fused_attn=True, qk_norm=True).eval()
    with torch.no_grad():
        for p in list(og.parameters()) + list(od.parameters()):
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.02)
        og.w_avg.normal_()
    G = gat.GATGenerator(**gat._infer_kwargs(og.state_dict(), True)).eval()
    D = gat.GATDiscriminator(**gat._infer_kwargs(od.state_dict(), False)).eval()
    G.load_state_dict(og.state_dict(), strict=True)
    D.load_state_dict(od.state_dict(), strict=True)
    z, y = torch.randn(2, 64), torch.tensor([1, 9])
    with torch.no_grad():
        ref = og(x=torch.zeros(2, 4, 32, 32), y=y, z=z, multiscale=True, truncation_psi=0.3)
        out = G(z, y, multiscale=True, truncation_psi=0.3)
        assert torch.allclose(ref, out, atol=1e-5)
        ref_cfg = og(x=torch.zeros(2, 4, 32, 32), y=y, z=z, guidance_scale=1.5)
        assert torch.allclose(ref_cfg, G(z, y, guidance_scale=1.5), atol=1e-5)
        assert torch.allclose(od(ref, y).squeeze(-1), D(out, y), atol=1e-5)


def test_official_checkpoint_roundtrip(tmp_path):
    from ganplay import checkpoint
    G, D, _ = tiny()
    D2 = gat.GATDiscriminator(size=None, depth=4, hidden_size=64, num_heads=4, patch_size=2, input_size=8,
                              num_classes=3, cmap_dim=32, z_dim=16, projector_dim=32)  # with DINOv2 head
    path = tmp_path / "gat-official.pt"
    torch.save({"generator": G.state_dict(), "discriminator": D2.state_dict(), "ema": G.state_dict(),
                "args": argparse.Namespace(model="GAT-T/2"), "steps": 1}, path)
    L = checkpoint.load(str(path))
    assert L.family == "gat" and L.D.z_dim == 16 and L.G_kwargs["depth"] == 4
    z, c = torch.randn(2, 64), torch.tensor([0, 2])
    with torch.no_grad():
        assert torch.allclose(L.G_ema(z, c), G(z, c))
    # native round trip
    p2 = tmp_path / "native.pt"
    checkpoint.save(str(p2), "gat", L.G, L.D, L.G_ema, L.G_kwargs, L.D_kwargs)
    L2 = checkpoint.load(str(p2))
    with torch.no_grad():
        assert torch.allclose(L2.G_ema(z, c), G(z, c))


def test_adapt_classes():
    G, D, kw = tiny(num_classes=10)
    before = G.blocks[0].attn.qkv.weight.clone()
    gk, dk = gat.adapt_classes(G, D, dict(kw), dict(kw), 38, verbose=False)
    assert gk["num_classes"] == dk["num_classes"] == 38
    assert G.y_embedder.embedding_table.weight.shape[0] == 38 and G.w_avg.shape[0] == 38
    assert D.y_embedder.embedding_table.weight.shape[0] == 38
    assert torch.equal(before, G.blocks[0].attn.qkv.weight)
    out = G(torch.randn(2, 64), torch.tensor([0, 37]), multiscale=True)
    assert out.shape == (4, 2, 4, 8, 8) and D(out, torch.tensor([0, 37])).shape == (2,)


def test_diffaugment_replay():
    x = torch.randn(4, 4, 8, 8)
    a, params = diff_augment(x)
    b, _ = diff_augment(x, params=params)
    assert torch.equal(a, b)


def test_mng_noise():
    t = mng_schedule()
    assert t[0] > t[1] > t[2] > t[3] and abs(t[-1] - 0.01) < 1e-9
    xs = torch.randn(4, 2, 4, 8, 8)
    a, noise = mng_noise(xs)
    b, _ = mng_noise(xs, seed_noise=noise)
    assert torch.equal(a, b)
    # the coarsest scale carries the most noise
    resid = [(a[i] - (1 - t[i]) * xs[i]).std().item() for i in range(4)]
    assert resid[0] > resid[1] > resid[2] > resid[3]


@pytest.mark.parametrize("gp,mng", [("approx", True), ("exact", True), ("approx", False)])
def test_loss_steps(gp, mng):
    G, D, _ = tiny(num_scales=4 if mng else 1)
    loss = GATLoss(G, D, gp=gp, mng=mng)
    real = torch.randn(4, 4, 8, 8)
    c = torch.tensor([0, 1, 2, 0])
    ld, sd = loss.d_step(real, c, torch.randn(4, 64))
    ld.backward()
    assert torch.isfinite(ld) and "D/r1" in sd and "D/r2" in sd
    assert any(p.grad is not None for p in D.parameters())
    lg, _ = loss.g_step(real, c, torch.randn(4, 64))
    lg.backward()
    assert torch.isfinite(lg) and G.blocks[0].attn.qkv.weight.grad is not None


def test_stylegan2_make_conditional():
    from ganplay.models import build, preset
    from ganplay.training.transfer import make_conditional
    gk, dk = preset("stylegan2", 32, "small")
    G, D = build("stylegan2", gk, dk)
    G2, D2, gk2, dk2, fresh = make_conditional("stylegan2", G, D, gk, dk, 5, verbose=False)
    assert gk2["c_dim"] == 5 and G2.c_dim == 5 and D2.c_dim == 5
    z = torch.randn(3, G.z_dim)
    c = torch.eye(5)[[0, 2, 4]]
    with torch.no_grad():
        a = G(z, torch.zeros(3, 0), noise_mode="const")
        b = G2(z, c, noise_mode="const")
    assert torch.allclose(a, b, atol=1e-4)  # identical output for every class at step 0
    assert D2(b, c).shape == (3,)


def test_split(tmp_path):
    from PIL import Image

    from ganplay.data.split import load_split, make_split
    for cls, n in (("a", 20), ("b", 7)):
        os.makedirs(tmp_path / "raw" / cls)
        for i in range(n):
            Image.new("RGB", (8, 8)).save(tmp_path / "raw" / cls / f"{i}.png")
    meta = make_split(str(tmp_path / "raw"), str(tmp_path / "s.json"), seed=1)
    assert meta["counts"]["a"] == {"train": 16, "val": 2, "test": 2}
    assert sum(meta["counts"]["b"].values()) == 7 and meta["counts"]["b"]["test"] >= 1
    tr, names = load_split(str(tmp_path / "s.json"), "train")
    te, _ = load_split(str(tmp_path / "s.json"), "test")
    assert names == ["a", "b"] and not set(tr) & set(te)
