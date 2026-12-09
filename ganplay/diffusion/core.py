"""One wrapper for every diffusion family: build / load / save / sample.

    m = load("checkpoints/edm2-img64-s-autog.pkl", device="cuda")      # or a DiT/SiT .pt, or a native .pt
    img = m.sample(seeds=range(8), class_idx=207)                         # [-1, 1] pixels, [B, 3, H, W]

Native checkpoint layout (weights_only-safe):
    {kind: 'diffusion', family, net_kwargs, net, ema (state dicts), cur_nimg, config,
     extra: {latent, cond, vae}}
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

import numpy as np
import torch

from .. import legacy
from . import dit, edm2
from .samplers import GaussianDDPM, edm2_guided, edm_sampler, flow_sampler
from .vae import LatentCodec, load_vae

FAMILIES = {
    "edm2": dict(
        paper="Analyzing and Improving the Training Dynamics of Diffusion Models (Karras et al., CVPR 2024)",
        notes="Magnitude-preserving UNet + forced weight norm + post-hoc EMA. Pixel (img64) or SD-VAE latent "
              "(img512). Heun sampler, 32 steps; autoguidance with a smaller model.",
        sizes=list(edm2.SIZES)),
    "dit": dict(
        paper="Scalable Diffusion Models with Transformers (Peebles & Xie, ICCV 2023)",
        notes="Latent transformer, adaLN-Zero conditioning. DDPM eps-prediction + learned variance, CFG.",
        sizes=["S/2", "S/4", "B/2", "B/4", "L/2", "XL/2"]),
    "sit": dict(
        paper="SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant "
              "Transformers (Ma et al., ECCV 2024)",
        notes="Same network as DiT, trained with flow matching (velocity on a linear path). ODE sampler, CFG.",
        sizes=["S/2", "S/4", "B/2", "B/4", "L/2", "XL/2"]),
}

DEFAULTS = {  # sampling defaults per family
    "edm2": dict(steps=32, guidance=1.0, method="heun"),
    "dit": dict(steps=250, guidance=4.0, method="ddpm"),
    "sit": dict(steps=50, guidance=4.0, method="heun"),
}

DEFAULT_VAE = "sd-vae-ft-mse"


def build_net(family: str, net_kwargs: dict) -> torch.nn.Module:
    if family == "edm2":
        return edm2.Precond(**net_kwargs)
    if family in ("dit", "sit"):
        return dit.DiT(**net_kwargs)
    raise KeyError(f"unknown diffusion family '{family}' (have {list(FAMILIES)})")


def preset(family: str, resolution: int, size: str | None = None, num_classes: int = 0, latent: bool | None = None):
    """(net_kwargs, latent) for training from scratch. resolution = *pixel* resolution."""
    if family == "edm2":
        latent = resolution >= 256 if latent is None else latent
        res = resolution // 8 if latent else resolution
        return edm2.preset(res, size or "xs", img_channels=4 if latent else 3, label_dim=num_classes), latent
    if latent is False:
        raise ValueError("DiT/SiT here are latent models (SD-VAE); use resolution >= 64")
    kw = dit.preset(resolution // 8, size or "S/2", num_classes=max(num_classes, 1), learn_sigma=(family == "dit"))
    return kw, True


@dataclass
class DiffusionModel:
    family: str
    net_kwargs: dict
    net: torch.nn.Module            # raw training weights
    ema: torch.nn.Module            # weights used for sampling
    latent: bool = False
    cond: bool = True               # use class labels? (False -> null / zero label)
    vae_name: str = DEFAULT_VAE
    cur_nimg: int = 0
    config: dict = field(default_factory=dict)
    source: str = ""
    extra: dict = field(default_factory=dict)
    _codec: LatentCodec | None = None

    # -- shapes / labels ---------------------------------------------------------------------------
    @property
    def num_classes(self) -> int:
        k = self.net_kwargs
        return int(k.get("label_dim", 0) if self.family == "edm2" else k.get("num_classes", 0))

    @property
    def net_resolution(self) -> int:
        return int(self.net_kwargs["img_resolution"] if self.family == "edm2" else self.net_kwargs["input_size"])

    @property
    def net_channels(self) -> int:
        return int(self.net_kwargs["img_channels"] if self.family == "edm2" else self.net_kwargs["in_channels"])

    @property
    def img_resolution(self) -> int:
        return self.net_resolution * (8 if self.latent else 1)

    def codec(self, device) -> LatentCodec | None:
        if not self.latent:
            return None
        if self._codec is None:
            from ..zoo import resolve
            vae = load_vae(resolve(self.vae_name), device=device,
                           dtype=torch.float16 if str(device).startswith("cuda") else torch.float32)
            self._codec = LatentCodec(vae, style="edm2" if self.family == "edm2" else "sd")
        self._codec.vae.to(device)
        return self._codec

    def labels_for(self, n, class_idx=None, seeds=None, device="cpu", onehot=None):
        """EDM2 -> one-hot float [n, label_dim] or None; DiT/SiT -> int [n] (null label = num_classes)."""
        nc = self.num_classes
        if not self.cond or nc == 0:
            idx = None
        elif class_idx is not None:
            idx = torch.full([n], int(class_idx), dtype=torch.long)
        else:
            seeds = list(seeds) if seeds is not None else list(range(n))
            idx = torch.tensor([np.random.RandomState(s).randint(nc) for s in seeds], dtype=torch.long)
        if self.family == "edm2":
            if idx is None:
                return None
            return torch.nn.functional.one_hot(idx, nc).float().to(device)
        if idx is None:
            idx = torch.full([n], nc, dtype=torch.long)  # null label row (CFG embedding)
        return idx.to(device)

    def noise(self, seeds, device):
        shape = [self.net_channels, self.net_resolution, self.net_resolution]
        return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(int(s))) for s in seeds]).to(device)

    # -- sampling ----------------------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, seeds=range(8), class_idx=None, steps=None, guidance=None, method=None, gnet=None,
               device=None, batch=8, net=None, return_latents=False, callback=None):
        """Generate images in [-1, 1]. gnet (EDM2): guiding network for autoguidance."""
        net = (net or self.ema).eval()
        device = device or next(net.parameters()).device
        d = DEFAULTS[self.family]
        steps = steps or d["steps"]
        guidance = d["guidance"] if guidance is None else guidance
        method = method or d["method"]
        seeds = list(seeds)
        outs = []
        for i in range(0, len(seeds), batch):
            s = seeds[i:i + batch]
            noise = self.noise(s, device)
            labels = self.labels_for(len(s), class_idx, s, device)
            if self.family == "edm2":
                g = gnet.ema.eval() if isinstance(gnet, DiffusionModel) else gnet
                x = edm_sampler(edm2_guided(net, labels, g, guidance if g is not None else 1.0), noise,
                                num_steps=steps, callback=callback)
            else:
                amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=(torch.device(device).type == "cuda"))
                with amp:
                    if self.family == "dit":
                        x = GaussianDDPM.respaced(steps).sample(_dit_cfg(net, labels, guidance, self.cond), noise,
                                                                method=method, callback=callback)
                    else:
                        x = flow_sampler(_sit_cfg(net, labels, guidance, self.cond), noise, num_steps=steps,
                                         method=method, callback=callback)
            outs.append(x)
        z = torch.cat(outs)
        if return_latents:
            return z
        return self.decode(z)

    def decode(self, z):
        """Model space (pixels or latents) -> image in [-1, 1]."""
        codec = self.codec(z.device)
        return codec.decode(z) if codec is not None else z.float().clamp(-1, 1)


def _dit_cfg(net, y, scale, cond):
    nc = net.num_classes
    if scale == 1 or not cond:
        return lambda x, t: net(x, t, y)

    def fn(x, t):
        out = net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, nc)]))
        C = x.shape[1]
        cond_out, unc_out = out.chunk(2)
        eps = unc_out[:, :C] + scale * (cond_out[:, :C] - unc_out[:, :C])  # guide all latent channels
        return torch.cat([eps, cond_out[:, C:]], dim=1)
    return fn


def _sit_cfg(net, y, scale, cond):
    nc = net.num_classes
    C = net.in_channels
    if scale == 1 or not cond:
        return lambda x, t: net(x, t, y)[:, :C]

    def fn(x, t):
        out = net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, nc)]))[:, :C]
        c, u = out.chunk(2)
        return u + scale * (c - u)
    return fn


# ---------------------------------------------------------------------------- load / save


def is_diffusion_checkpoint(path: str, family_hint: str | None = None) -> bool:
    if family_hint in FAMILIES:
        return True
    if family_hint is not None:
        return False
    name = os.path.basename(path).lower()
    if name.startswith("gat"):
        return False
    if any(k in name for k in ("edm2", "dit-", "sit-")):
        return True
    if path.endswith(".pt"):
        try:
            ck = torch.load(path, map_location="meta", weights_only=True, mmap=True)
        except Exception:
            return False
        from ..models.gat import is_official as is_gat
        if not isinstance(ck, dict) or ck.get("family") == "gat" or is_gat(ck):
            return False
        return isinstance(ck, dict) and (ck.get("kind") == "diffusion" or "x_embedder.proj.weight" in ck
                                         or "x_embedder.proj.weight" in (ck.get("ema") or {}))
    return False


def _finish(family, kw, sd_ema, sd_net=None, device="cpu", with_net=True, dtype=None, **extra) -> DiffusionModel:
    ema = build_net(family, kw)
    ema.load_state_dict(sd_ema, strict=True)
    ema = ema.eval().requires_grad_(False).to(device=device, dtype=dtype)
    if with_net:  # separate trainable copy (training); otherwise share the EMA weights (inference only)
        net = build_net(family, kw)
        net.load_state_dict(sd_net if sd_net is not None else sd_ema, strict=True)
        net = net.to(device)
    else:
        net = ema
    return DiffusionModel(family, kw, net, ema, **extra)


def load(path: str, device="cpu", family_hint: str | None = None, with_net=True, dtype=None) -> DiffusionModel:
    """Load an official EDM2 .pkl, an official DiT/SiT .pt, or a native ganplay diffusion .pt.

    with_net=False: inference only (no second trainable copy). dtype=torch.bfloat16 halves memory
    (DiT/SiT; EDM2 already runs its UNet in fp16 internally)."""
    kw_load = dict(device=device, with_net=with_net, dtype=dtype)
    if path.endswith(".pkl"):
        nets = legacy.read_pickle(path)
        info = nets.get("ema")
        if not isinstance(info, legacy.NetInfo) or not info.class_name.endswith("Precond"):
            raise ValueError(f"{path}: not an EDM2 pickle")
        kw = dict(info.init_kwargs)
        kw.setdefault("use_fp16", info.attrs.get("use_fp16", True))
        enc = nets.get("encoder")
        latent = isinstance(enc, legacy.NetInfo) and "StabilityVAE" in enc.class_name
        loss = nets.get("loss_fn")
        cfg = {"P_mean": loss.attrs.get("P_mean"), "P_std": loss.attrs.get("P_std")} \
            if isinstance(loss, legacy.NetInfo) else {}
        m = _finish("edm2", kw, info.state_dict, **kw_load, latent=latent, cond=kw.get("label_dim", 0) > 0,
                    source=path, config=cfg)
        m.extra["module_src"] = info.module_src
        return m

    ck = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ck, dict) and ck.get("kind") == "diffusion":
        ex = ck.get("extra", {})
        return _finish(ck["family"], ck["net_kwargs"], ck["ema"], ck["net"], **kw_load,
                       latent=ex.get("latent", False), cond=ex.get("cond", True), vae_name=ex.get("vae", DEFAULT_VAE),
                       cur_nimg=ck.get("cur_nimg", 0), config=ck.get("config", {}), source=path, extra=ex)
    sd = ck.get("ema", ck) if isinstance(ck, dict) else ck
    if "x_embedder.proj.weight" not in sd:
        raise ValueError(f"{path}: unrecognised checkpoint")
    family = family_hint or ("sit" if "sit" in os.path.basename(path).lower() else "dit")
    kw = dit.kwargs_from_state_dict(sd)
    return _finish(family, kw, sd, **kw_load, latent=True, cond=True, source=path)


def save(path: str, m: DiffusionModel, cur_nimg=0, config=None, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ex = dict(latent=m.latent, cond=m.cond, vae=m.vae_name)
    ex.update({k: v for k, v in (extra or {}).items() if isinstance(v, (int, float, str, bool, list, dict))})
    torch.save(dict(kind="diffusion", family=m.family, net_kwargs=m.net_kwargs, net=m.net.state_dict(),
                    ema=m.ema.state_dict(), cur_nimg=int(cur_nimg), config=config or {}, extra=ex), path)


def new_model(family, net_kwargs, latent, cond=True, device="cpu", vae_name=DEFAULT_VAE) -> DiffusionModel:
    net = build_net(family, net_kwargs).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    return DiffusionModel(family, net_kwargs, net, ema, latent=latent, cond=cond, vae_name=vae_name)
