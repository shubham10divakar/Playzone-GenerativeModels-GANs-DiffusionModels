"""Fast CPU tests for the diffusion side. Run: python -m pytest -q tests/test_diffusion.py"""
import os

import numpy as np
import pytest
import torch
from PIL import Image

from ganplay import diffusion
from ganplay.diffusion import dit, edm2, samplers
from ganplay.diffusion.trainer import PowerEMA, select_trainable, std_to_exp
from ganplay.diffusion.vae import AutoencoderKL, LatentCodec

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tiny_edm2(res=16, label_dim=0):
    kw = edm2.preset(res, "xxs", img_channels=3, label_dim=label_dim)
    kw.update(model_channels=16, num_blocks=1)
    return kw


def _tiny_dit(learn_sigma=True, num_classes=3):
    return dict(input_size=8, patch_size=2, in_channels=4, hidden_size=32, depth=2, num_heads=2,
                num_classes=num_classes, learn_sigma=learn_sigma)


@pytest.mark.parametrize("label_dim", [0, 5])
def test_edm2_forward_and_logvar(label_dim):
    net = edm2.Precond(**_tiny_edm2(16, label_dim))
    x = torch.randn(2, 3, 16, 16)
    c = torch.eye(5)[:2] if label_dim else None
    D, logvar = net(x, torch.tensor([0.5, 3.0]), c, return_logvar=True)
    assert D.shape == x.shape and logvar.shape == (2, 1, 1, 1)
    assert torch.isfinite(D).all()


def test_edm2_forced_weight_norm():
    conv = edm2.MPConv(8, 4, [3, 3]).train()
    conv(torch.randn(1, 8, 5, 5))
    norms = conv.weight.flatten(1).norm(dim=1)
    assert torch.allclose(norms, torch.full_like(norms, np.sqrt(8 * 9)), rtol=1e-3)  # unit RMS per output channel


def test_dit_shapes_and_kwargs_inference():
    kw = _tiny_dit()
    net = dit.DiT(**kw)
    out = net(torch.randn(2, 4, 8, 8), torch.tensor([3, 999]), torch.tensor([0, 3]))  # 3 = null label
    assert out.shape == (2, 8, 8, 8)
    inferred = dit.kwargs_from_state_dict(net.state_dict())
    for k in ("input_size", "patch_size", "in_channels", "hidden_size", "depth", "num_classes", "learn_sigma"):
        assert inferred[k] == kw[k], k


def test_ddpm_respacing_identity_and_sampling():
    full = samplers.GaussianDDPM()
    same = samplers.GaussianDDPM.respaced(1000)
    assert np.allclose(full.betas, same.betas)
    sp = samplers.GaussianDDPM.respaced(10)
    assert sp.num_timesteps == 10 and sp.timestep_map[0] == 0 and sp.timestep_map[-1] == 999
    net = dit.DiT(**_tiny_dit()).eval()
    y = torch.tensor([1, 2])
    for method in ("ddpm", "ddim"):
        x = sp.sample(lambda x, t: net(x, t, y), torch.randn(2, 4, 8, 8), method=method)
        assert torch.isfinite(x).all()


def test_losses_backprop():
    net = edm2.Precond(**_tiny_edm2(16)).train()
    loss = samplers.edm2_loss(net, torch.randn(2, 3, 16, 16), None)
    loss.sum().backward()
    assert net.unet.out_gain.grad is not None
    d = dit.DiT(**_tiny_dit()).train()
    loss = samplers.GaussianDDPM().training_loss(d, torch.randn(2, 4, 8, 8), torch.tensor([0, 1]))
    loss.mean().backward()
    s = dit.DiT(**_tiny_dit(learn_sigma=False)).train()
    samplers.flow_loss(s, torch.randn(2, 4, 8, 8), torch.tensor([0, 1])).mean().backward()


def test_edm_and_flow_samplers_finite():
    net = edm2.Precond(**_tiny_edm2(16)).eval()
    x = samplers.edm_sampler(samplers.edm2_guided(net, None), torch.randn(2, 3, 16, 16), num_steps=4)
    assert torch.isfinite(x).all()
    s = dit.DiT(**_tiny_dit(learn_sigma=False)).eval()
    x = samplers.flow_sampler(lambda x, t: s(x, t, torch.tensor([0, 0])), torch.randn(2, 4, 8, 8), num_steps=3)
    assert torch.isfinite(x).all()


def test_select_trainable_modes():
    net = dit.DiT(**_tiny_dit())
    counts = {m: select_trainable("dit", net, m, last_n=1)[0] for m in ("bias", "cond", "full")}
    assert counts["bias"] < counts["cond"] < counts["full"]
    assert not net.pos_embed.requires_grad
    e = edm2.Precond(**_tiny_edm2(16, 3))
    n_bias, n_total = select_trainable("edm2", e, "bias")
    assert 0 < n_bias < n_total


def test_power_ema_shares_frozen_and_tracks_trainable():
    import copy
    net = dit.DiT(**_tiny_dit())
    select_trainable("dit", net, "bias")
    ema_mod = copy.deepcopy(net)
    ema = PowerEMA(net, ema_mod, std=0.05)
    w = dict(net.named_parameters())
    we = dict(ema_mod.named_parameters())
    assert we["blocks.0.attn.qkv.weight"].data_ptr() == w["blocks.0.attn.qkv.weight"].data_ptr()  # shared
    assert we["final_layer.linear.bias"].data_ptr() != w["final_layer.linear.bias"].data_ptr()
    with torch.no_grad():
        w["final_layer.linear.bias"].add_(1.0)
    ema.update(cur_nimg=1000, batch=8)
    assert 0 < (we["final_layer.linear.bias"] - (w["final_layer.linear.bias"] - 1)).mean() < 1
    assert abs(std_to_exp(0.05) - 16.97) < 0.01 and abs(std_to_exp(0.10) - 6.94) < 0.01  # EDM2 paper values


def test_vae_shapes_and_old_key_remap(tmp_path):
    vae = AutoencoderKL().eval()
    x = torch.rand(1, 3, 32, 32) * 2 - 1
    mean, std = vae.encode(x)
    assert mean.shape == (1, 4, 4, 4)
    assert vae.decode(mean).shape == (1, 3, 32, 32)
    for style in ("sd", "edm2"):
        codec = LatentCodec(vae, style)
        z = codec.encode(x, sample=False)
        assert codec.decode(z).shape == x.shape
    # old diffusers names: query/key/value/proj_attn stored as 1x1 convs
    from safetensors.torch import save_file
    sd = {}
    for k, v in vae.state_dict().items():
        for new, old in (("to_q.", "query."), ("to_k.", "key."), ("to_v.", "value."), ("to_out.0.", "proj_attn.")):
            if new in k:
                k = k.replace(new, old)
                v = v[:, :, None, None] if v.ndim == 2 else v
        sd[k] = v.contiguous()
    save_file(sd, str(tmp_path / "vae.safetensors"))
    from ganplay.diffusion.vae import load_vae
    load_vae(str(tmp_path / "vae.safetensors"))


def test_native_checkpoint_roundtrip(tmp_path):
    m = diffusion.new_model("edm2", _tiny_edm2(16, 2), latent=False)
    p = str(tmp_path / "m.pt")
    diffusion.save(p, m, cur_nimg=123)
    assert diffusion.is_diffusion_checkpoint(p)
    m2 = diffusion.load(p)
    assert m2.family == "edm2" and m2.cur_nimg == 123 and m2.num_classes == 2
    for (k, a), b in zip(m.ema.state_dict().items(), m2.ema.state_dict().values()):
        assert torch.equal(a, b), k
    img = m2.sample(seeds=[0, 1], class_idx=1, steps=3, device="cpu")
    assert img.shape == (2, 3, 16, 16)


def test_trainer_smoke_cpu(tmp_path):
    from ganplay.diffusion.trainer import train
    d = tmp_path / "imgs"
    d.mkdir()
    rng = np.random.RandomState(0)
    for i in range(8):
        Image.fromarray(rng.randint(0, 255, (16, 16, 3), dtype=np.uint8)).save(d / f"{i}.png")
    run = train(dict(family="edm2", size="xxs", data=str(d), batch=4, kimg=0.008, device="cpu", workers=0,
                     run_dir=str(tmp_path / "runs"), log_every_kimg=0.004, snapshot_every_kimg=1,
                     sample=dict(steps=2, grid_size=2, every_kimg=1)))
    assert os.path.exists(os.path.join(run, "checkpoints", "latest.pt"))
    m = diffusion.load(os.path.join(run, "checkpoints", "latest.pt"))
    assert m.cur_nimg == 8


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "checkpoints", "edm2-img64-xs-guide.pkl")),
                    reason="official EDM2 checkpoint not downloaded")
def test_load_official_edm2():
    m = diffusion.load(os.path.join(ROOT, "checkpoints", "edm2-img64-xs-guide.pkl"), with_net=False)
    assert m.family == "edm2" and m.num_classes == 1000 and not m.latent


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "checkpoints", "sd-vae-ft-mse.safetensors")),
                    reason="SD VAE not downloaded")
def test_load_official_vae():
    from ganplay.diffusion.vae import load_vae
    load_vae(os.path.join(ROOT, "checkpoints", "sd-vae-ft-mse.safetensors"))
