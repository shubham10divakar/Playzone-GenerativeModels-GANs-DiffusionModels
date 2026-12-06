"""Train / fine-tune EDM2, DiT and SiT on your own image folder or zip.

Same run-dir layout as the GAN trainer (runs/00007-<name>/):
    config.yaml, log.jsonl, samples/ (reals.png, fakes000000.png, ...), checkpoints/ (snapshot-*.pt, latest.pt)

Transfer modes (`transfer.mode`) - what gets trained:
    full    every weight
    cond    conditioning pathways only: noise/class embeddings, per-block modulation (DiT adaLN /
            EDM2 emb_linear + gains), biases, output layer
    bias    DiffFit-style minimal set: biases, embeddings, gains, output layer  (~1% of DiT-XL)
    last    the last `last_n` blocks (DiT) / decoder blocks (EDM2) + embeddings + output layer
Plus `transfer.freeze` / `transfer.train_only`: lists of regexes over parameter names.

EMA: EDM2's power-function EMA (`ema_std`, relative width - works for any run length) on the
trainable weights only; frozen weights are shared with the EMA copy to save memory.
"""
from __future__ import annotations

import copy
import glob
import json
import math
import os
import re
import time

import numpy as np
import torch
import yaml

from ..data import ImageDataset
from ..training.trainer import merge
from ..utils import count_params, next_run_dir, save_grid, set_seed
from . import core, edm2
from .samplers import GaussianDDPM, edm2_loss, flow_loss

DEFAULTS = dict(
    name=None,
    family="edm2",               # edm2 | dit | sit   (ignored when resuming)
    size=None,                   # from scratch: edm2 xxs..xxl (default xs) / dit,sit 'S/2'..'XL/2' (default S/2)
    latent=None,                 # edm2 from scratch: None=auto (latent for res >= 256)
    resume=None,                 # zoo name or path: edm2 .pkl, DiT/SiT .pt, native .pt
    data=None,
    resolution=None,             # pixel resolution (default: dataset / checkpoint)
    use_labels=True,
    mirror=True,
    max_images=None,
    batch=32,
    batch_gpu=None,              # micro-batch (gradient accumulation) - default = batch
    kimg=200,
    lr=None,                     # auto: edm2 1e-3 fine-tune / paper ref_lr scratch ; dit,sit 1e-4 (bias/cond 1e-3)
    lr_decay_batches=None,       # edm2 inverse-sqrt decay reference (batches). auto: 0 fine-tune, 35000 scratch
    lr_rampup_kimg=None,         # auto: 0 fine-tune, 100 scratch
    betas=None,                  # auto: edm2 (0.9, 0.99) ; dit,sit (0.9, 0.999)
    weight_decay=0.0,
    ema_std=0.05,                # power-function EMA width (EDM2 paper); 0 disables EMA
    P_mean=None,                 # edm2 noise distribution (auto from checkpoint / paper)
    P_std=None,
    dropout=None,                # override block dropout (edm2) - useful for tiny datasets
    class_dropout=0.1,           # dit/sit label dropout -> keeps classifier-free guidance alive
    transfer=dict(mode="full", last_n=4, freeze=[], train_only=[]),
    precision="bf16",            # bf16 | fp16 | fp32  (autocast for dit/sit, UNet dtype for edm2)
    grad_checkpointing="auto",   # dit/sit: auto = on for L / XL
    vae="sd-vae-ft-mse",
    sample=dict(steps=None, guidance=None, every_kimg=10, grid_size=16, class_idx=None),
    fid=dict(every_kimg=0, num_gen=5000),
    tf32=True,
    workers=2,
    seed=0,
    device="cuda",
    run_dir="runs",
    log_every_kimg=1,
    snapshot_every_kimg=50,
    keep_snapshots=2,
)


# ---------------------------------------------------------------------------- what to train

_COND = {
    "edm2": [r"emb_noise", r"emb_label", r"emb_linear", r"emb_gain", r"out_gain", r"out_conv", r"logvar_"],
    "dit": [r"\.bias$", r"t_embedder", r"y_embedder", r"adaLN_modulation", r"final_layer"],
}
_BIAS = {
    "edm2": [r"emb_noise", r"emb_label", r"emb_gain", r"out_gain", r"out_conv", r"logvar_"],
    "dit": [r"\.bias$", r"y_embedder", r"final_layer"],
}


def select_trainable(family: str, net: torch.nn.Module, mode="full", last_n=4, freeze=(), train_only=()):
    fam = "edm2" if family == "edm2" else "dit"
    names = [n for n, _ in net.named_parameters()]
    if mode == "full":
        keep = set(names)
    elif mode in ("cond", "bias"):
        pats = (_COND if mode == "cond" else _BIAS)[fam]
        keep = {n for n in names if any(re.search(p, n) for p in pats)}
    elif mode == "last":
        if fam == "dit":
            depth = len(net.blocks)
            pats = [rf"^blocks\.({'|'.join(str(i) for i in range(depth - last_n, depth))})\."] + _BIAS["dit"]
        else:
            dec = list(net.unet.dec.keys())[-last_n:]
            pats = [rf"^unet\.dec\.{re.escape(k)}\." for k in dec] + _BIAS["edm2"]
        keep = {n for n in names if any(re.search(p, n) for p in pats)}
    else:
        raise ValueError(f"transfer.mode must be full|cond|bias|last, got {mode}")
    if train_only:
        keep = {n for n in names if any(re.search(p, n) for p in train_only)}
    keep -= {n for n in names if any(re.search(p, n) for p in freeze)}
    for n, p in net.named_parameters():
        p.requires_grad_(n in keep and n != "pos_embed")
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return n_train, count_params(net)


# ---------------------------------------------------------------------------- EMA


def std_to_exp(std):
    t = float(std) ** -2
    return float(np.roots([1, 7, 16 - t, 12 - t]).real.max())


class PowerEMA:
    """EDM2 power-function EMA on trainable params; frozen params are *shared* with the training net."""

    def __init__(self, net, ema_module, std=0.05):
        self.net, self.ema, self.exp = net, ema_module, std_to_exp(std) if std else None
        self.pairs = []
        for (_, pe), (_, pn) in zip(ema_module.named_parameters(), net.named_parameters()):
            if pn.requires_grad:
                pe.data = pn.data.detach().clone()
                self.pairs.append((pe, pn))
            else:
                pe.data = pn.data  # shared storage, no extra memory
        for be, bn in zip(ema_module.buffers(), net.buffers()):
            be.data = bn.data.clone()

    @torch.no_grad()
    def update(self, cur_nimg, batch):
        if self.exp is None:
            beta = 0.0
        else:
            beta = (1 - batch / max(cur_nimg, batch)) ** (self.exp + 1)
        for pe, pn in self.pairs:
            pe.lerp_(pn.detach(), 1 - beta)


# ---------------------------------------------------------------------------- trainer


def _infinite(loader):
    while True:
        yield from loader


class DiffusionTrainer:
    def __init__(self, cfg: dict):
        self.cfg = cfg = merge(DEFAULTS, cfg)
        if not cfg["data"]:
            raise ValueError("config needs `data:` (a folder or .zip of images)")
        self.device = dev = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = cfg["tf32"]
        torch.backends.cudnn.allow_tf32 = cfg["tf32"]
        set_seed(cfg["seed"])
        self.finetune = bool(cfg["resume"])

        # ---- model (kept on CPU until the trainable set is decided) ------------------------------
        if self.finetune:
            print(f"Loading {cfg['resume']} ...")
            from ..zoo import family_of, resolve
            m = core.load(resolve(cfg["resume"]), device="cpu", family_hint=family_of(cfg["resume"]))
            self.family = m.family
            res = m.img_resolution
            if cfg["resolution"] and cfg["resolution"] != res:
                print(f"  NOTE: resolution {cfg['resolution']} != checkpoint {res}; using {res}")
            self.dataset = ImageDataset(cfg["data"], resolution=res, use_labels=cfg["use_labels"],
                                        xflip=cfg["mirror"], max_size=cfg["max_images"])
        else:
            self.family = cfg["family"]
            self.dataset = ImageDataset(cfg["data"], resolution=cfg["resolution"], use_labels=cfg["use_labels"],
                                        xflip=cfg["mirror"], max_size=cfg["max_images"])
            res = self.dataset.resolution
            nc = self.dataset.c_dim if cfg["use_labels"] else 0
            kw, latent = core.preset(self.family, res, cfg["size"], num_classes=nc, latent=cfg["latent"])
            if self.family in ("dit", "sit"):
                kw["class_dropout_prob"] = cfg["class_dropout"]
            m = core.new_model(self.family, kw, latent, cond=nc > 0, vae_name=cfg["vae"])
        m.vae_name = cfg["vae"] if not self.finetune else m.vae_name
        self.m = m
        self.res = res
        self._adapt_labels()
        if cfg["dropout"] is not None and self.family == "edm2":
            for b in m.net.modules():
                if isinstance(b, edm2.Block):
                    b.dropout = float(cfg["dropout"])

        # ---- trainable subset, memory-light EMA --------------------------------------------------
        tr = cfg["transfer"]
        mode = tr.get("mode", "full") if self.finetune else "full"
        self.n_train, self.n_total = select_trainable(self.family, m.net, mode, tr.get("last_n", 4),
                                                      tr.get("freeze", []), tr.get("train_only", []))
        self.mode = mode
        m.net.to(dev)
        m.ema = copy.deepcopy(m.net) if m.ema is m.net else m.ema
        m.ema.eval().requires_grad_(False)
        self.ema = PowerEMA(m.net, m.ema, cfg["ema_std"])
        m.ema.to(dev)
        if self.family == "edm2":
            m.net.precision = cfg["precision"]
            m.ema.precision = "fp16" if cfg["precision"] == "fp16" else "bf16" if cfg["precision"] == "bf16" else "fp32"
        else:
            gc = cfg["grad_checkpointing"]
            m.net.grad_checkpointing = (m.net_kwargs["hidden_size"] >= 1024) if gc == "auto" else bool(gc)

        # ---- hyper-parameters --------------------------------------------------------------------
        small_set = mode in ("bias", "cond")
        if self.family == "edm2":
            size = next((k for k, v in edm2.SIZES.items() if v == m.net_kwargs.get("model_channels")), "s")
            paper = edm2.PAPER["img64" if not m.latent else "img512"]
            self.lr = cfg["lr"] or (1e-3 if self.finetune else paper["lr"].get(size, 0.01))
            self.lr_decay = cfg["lr_decay_batches"] if cfg["lr_decay_batches"] is not None else \
                (0 if self.finetune else paper["decay"])
            self.P_mean = cfg["P_mean"] if cfg["P_mean"] is not None else m.config.get("P_mean") or paper["P_mean"]
            self.P_std = cfg["P_std"] if cfg["P_std"] is not None else m.config.get("P_std") or paper["P_std"]
            betas = cfg["betas"] or (0.9, 0.99)
        else:
            self.lr = cfg["lr"] or (1e-3 if small_set else 1e-4)
            self.lr_decay = cfg["lr_decay_batches"] or 0
            betas = cfg["betas"] or (0.9, 0.999)
        self.lr_rampup = cfg["lr_rampup_kimg"] if cfg["lr_rampup_kimg"] is not None else (0 if self.finetune else 100)
        params = [p for p in m.net.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(params, lr=self.lr, betas=tuple(betas), eps=1e-8,
                                    weight_decay=cfg["weight_decay"]) if self.family == "edm2" else \
            torch.optim.AdamW(params, lr=self.lr, betas=tuple(betas), weight_decay=cfg["weight_decay"])
        self.ddpm = GaussianDDPM() if self.family == "dit" else None

    def _adapt_labels(self):
        """Match the class-embedding to the dataset: new label set -> fresh embedding; no labels -> null label."""
        m, ds, cfg = self.m, self.dataset, self.cfg
        nc_data = ds.c_dim if cfg["use_labels"] else 0
        self.labeled = nc_data > 0
        if not self.finetune:
            return
        if nc_data == 0:
            m.cond = False
            if m.num_classes:
                print("  dataset has no labels -> training with the null / zero class label")
            return
        if nc_data == m.num_classes:
            m.cond = True
            return
        print(f"  dataset has {nc_data} classes, checkpoint {m.num_classes} -> new class embedding")
        for net in {id(m.net): m.net, id(m.ema): m.ema}.values():
            if self.family == "edm2":
                cemb = net.unet.emb_noise.out_channels
                net.unet.emb_label = edm2.MPConv(nc_data, cemb, kernel=[])
                net.label_dim = nc_data
            else:
                from .dit import LabelEmbedder
                hidden = net.y_embedder.embedding_table.weight.shape[1]
                net.y_embedder = LabelEmbedder(nc_data, hidden, cfg["class_dropout"])
                torch.nn.init.normal_(net.y_embedder.embedding_table.weight, std=0.02)
                net.num_classes = nc_data
        key = "label_dim" if self.family == "edm2" else "num_classes"
        m.net_kwargs = dict(m.net_kwargs, **{key: nc_data})
        if self.family != "edm2":
            m.net_kwargs["class_dropout_prob"] = cfg["class_dropout"]
        if m.ema is not m.net:
            m.ema.load_state_dict(m.net.state_dict())
        m.cond = True

    # ------------------------------------------------------------------------------------------------
    def _lr(self, cur_nimg, B):
        lr = self.lr
        if self.lr_decay:
            lr /= math.sqrt(max(cur_nimg / (self.lr_decay * B), 1))
        if self.lr_rampup:
            lr *= min(cur_nimg / (self.lr_rampup * 1000), 1)
        return lr

    def _batch(self, it):
        img, c = next(it)
        x = img.to(self.device, non_blocking=True).float() / 127.5 - 1
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        codec = self.m.codec(self.device)
        if codec is not None:
            x = codec.encode(x)
        c = c.to(self.device) if self.labeled else None
        return x, c

    def _labels(self, c, n):
        """Dataset one-hot -> family label format."""
        m = self.m
        if self.family == "edm2":
            return c if (c is not None and m.cond) else None
        if c is not None and m.cond:
            return c.argmax(dim=1)
        return torch.full([n], m.num_classes, device=self.device, dtype=torch.long)

    def _loss(self, x, c):
        net, labels = self.m.net, self._labels(c, x.shape[0])
        if self.family == "edm2":
            return edm2_loss(net, x, labels, self.P_mean, self.P_std)
        amp = torch.autocast("cuda", dtype=torch.bfloat16 if self.cfg["precision"] == "bf16" else torch.float16,
                             enabled=self.device.type == "cuda" and self.cfg["precision"] != "fp32")
        with amp:
            if self.family == "dit":
                return self.ddpm.training_loss(net, x, labels)
            return flow_loss(net, x, labels)

    @torch.no_grad()
    def _samples(self, path):
        s = self.cfg["sample"]
        seeds = list(range(s["grid_size"]))
        cls = s["class_idx"]
        img = self.m.sample(seeds, class_idx=cls, steps=s["steps"] or {"edm2": 32, "dit": 100, "sit": 32}[self.family],
                            guidance=s["guidance"], device=self.device, batch=8)
        save_grid(img, path)

    def _snapshot(self, final=False):
        ck = os.path.join(self.run_dir, "checkpoints")
        os.makedirs(ck, exist_ok=True)
        resolved = dict(family=self.family, transfer_mode=self.mode)
        core.save(os.path.join(ck, "latest.pt"), self.m, self.cur_nimg, self.cfg, extra=resolved)
        # snapshots keep only EMA weights (net = ema -> shared storage, written once)
        snap = os.path.join(ck, f"snapshot-{self.cur_nimg // 1000:06d}.pt")
        net = self.m.net
        self.m.net = self.m.ema
        try:
            core.save(snap, self.m, self.cur_nimg, self.cfg, extra=resolved)
        finally:
            self.m.net = net
        snaps = sorted(glob.glob(os.path.join(ck, "snapshot-*.pt")))
        for old in snaps[:-self.cfg["keep_snapshots"]] if self.cfg["keep_snapshots"] else []:
            os.remove(old)
        return snap

    def _fid(self):
        from ..metrics.fid import compute_fid_fn
        m = self.m
        return compute_fid_fn(lambda seeds: m.sample(seeds, device=self.device, batch=16,
                                                     steps=self.cfg["sample"]["steps"]),
                              self.dataset, num_gen=self.cfg["fid"]["num_gen"], device=self.device)

    # ------------------------------------------------------------------------------------------------
    def run(self):
        cfg, m = self.cfg, self.m
        stem = os.path.splitext(os.path.basename(os.path.normpath(cfg["data"])))[0]
        self.run_dir = next_run_dir(cfg["run_dir"], cfg["name"] or f"{self.family}-{stem}")
        with open(os.path.join(self.run_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(dict(cfg, resolved=dict(family=self.family, resolution=self.res, latent=m.latent,
                                                   lr=self.lr, transfer_mode=self.mode, net_kwargs=m.net_kwargs,
                                                   trainable_params=self.n_train, dataset=self.dataset.describe())),
                           f, sort_keys=False)
        B = cfg["batch"]
        Bg = min(cfg["batch_gpu"] or B, B)
        rounds = max(B // Bg, 1)
        loader = torch.utils.data.DataLoader(self.dataset, batch_size=Bg, shuffle=True, drop_last=True,
                                             num_workers=cfg["workers"], pin_memory=True,
                                             persistent_workers=cfg["workers"] > 0)
        it = _infinite(loader)
        reals = next(iter(torch.utils.data.DataLoader(self.dataset, batch_size=cfg["sample"]["grid_size"],
                                                      shuffle=True)))[0].float() / 127.5 - 1
        save_grid(reals, os.path.join(self.run_dir, "samples", "reals.png"))
        self._samples(os.path.join(self.run_dir, "samples", "fakes000000.png"))

        print(f"\nRun dir   : {self.run_dir}")
        print(f"Family    : {self.family} @ {self.res}px ({'latent ' + str(m.net_resolution) if m.latent else 'pixel'})"
              f"  params {self.n_total / 1e6:.1f}M, trainable {self.n_train / 1e6:.2f}M ({self.mode})")
        print(f"Dataset   : {self.dataset.describe()}  labels={'yes' if m.cond else 'no'}")
        print(f"Hparams   : batch={B} (gpu {Bg} x {rounds}) lr={self.lr} ema_std={cfg['ema_std']} "
              f"precision={cfg['precision']}\n")

        total = int(cfg["kimg"] * 1000)
        self.cur_nimg = 0
        acc, t_last, nimg_last = [], time.time(), 0
        nxt = dict(log=cfg["log_every_kimg"] * 1000, sample=cfg["sample"]["every_kimg"] * 1000,
                   snap=cfg["snapshot_every_kimg"] * 1000, fid=(cfg["fid"]["every_kimg"] or 1e12) * 1000)
        m.net.train()
        while self.cur_nimg < total:
            self.opt.zero_grad(set_to_none=True)
            for _ in range(rounds):
                x, c = self._batch(it)
                loss = self._loss(x, c)
                (loss.sum() / B).backward()
                acc.append(loss.mean().item())
            lr = self._lr(self.cur_nimg + B, B)
            for g in self.opt.param_groups:
                g["lr"] = lr
            for p in m.net.parameters():
                if p.grad is not None:
                    torch.nan_to_num(p.grad, nan=0, posinf=0, neginf=0, out=p.grad)
            self.opt.step()
            self.cur_nimg += B
            self.ema.update(self.cur_nimg, B)

            done = self.cur_nimg >= total
            if self.cur_nimg >= nxt["log"] or done:
                nxt["log"] += cfg["log_every_kimg"] * 1000
                dt = time.time() - t_last
                spk = dt / max((self.cur_nimg - nimg_last) / 1000, 1e-8)
                t_last, nimg_last = time.time(), self.cur_nimg
                row = dict(kimg=self.cur_nimg / 1000, loss=float(np.mean(acc)), lr=lr, sec_per_kimg=spk,
                           mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if self.device.type == "cuda" else 0)
                acc.clear()
                print(f"kimg {row['kimg']:8.2f} | loss {row['loss']:.4f} | lr {lr:.2e} | {spk:.1f} s/kimg | "
                      f"{row['mem_gb']:.1f} GB", flush=True)
                with open(os.path.join(self.run_dir, "log.jsonl"), "a") as f:
                    f.write(json.dumps(row) + "\n")
            if self.cur_nimg >= nxt["sample"] or done:
                nxt["sample"] += cfg["sample"]["every_kimg"] * 1000
                self._samples(os.path.join(self.run_dir, "samples", f"fakes{self.cur_nimg // 1000:06d}.png"))
                m.net.train()
            if self.cur_nimg >= nxt["snap"] or done:
                nxt["snap"] += cfg["snapshot_every_kimg"] * 1000
                print(f"  snapshot -> {self._snapshot()}")
            if self.cur_nimg >= nxt["fid"] or (done and cfg["fid"]["every_kimg"]):
                nxt["fid"] += cfg["fid"]["every_kimg"] * 1000
                fid = self._fid()
                print(f"  FID{cfg['fid']['num_gen'] // 1000}k = {fid:.2f}")
                with open(os.path.join(self.run_dir, "log.jsonl"), "a") as f:
                    f.write(json.dumps({"kimg": self.cur_nimg / 1000, "fid": fid}) + "\n")
                m.net.train()
        print(f"\nDone. Results in {self.run_dir}")
        return self.run_dir


def train(cfg: dict):
    return DiffusionTrainer(cfg).run()
