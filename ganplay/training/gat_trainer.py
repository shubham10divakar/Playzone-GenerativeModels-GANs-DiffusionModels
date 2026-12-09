"""GAT training / fine-tuning in SD-VAE latent space (single GPU).

    python -m ganplay encode datasets/pv-train-256.zip datasets/pv-train-256-sdvae.npy     # once
    python -m ganplay train --config configs/scratch_gat.yaml

Same run-dir layout as the pixel GAN trainer (config.yaml, log.jsonl, samples/, checkpoints/, tb/).
Checkpoints are native ganplay .pt files (family "gat"), loadable by `sample`, `fid`, `inspect`, and as
`resume:` for further fine-tuning. `resume:` also accepts the official GAT checkpoint (gat-xl-2-256.pt).
"""
from __future__ import annotations

import copy
import glob
import json
import os
import time

import torch
import yaml

from .. import checkpoint
from ..data.latents import LatentDataset, sample_posterior
from ..models import gat
from ..utils import count_params, next_run_dir, save_grid, set_seed
from .runlog import ConsoleLog, EarlyCapture, run_dir_of
from .gat_loss import GATLoss

DEFAULTS = dict(
    name=None,
    family="gat",
    size="S/2",                  # GAT-S/2 (29M G). B/2, L/2, XL/2 ; patch 2 | 4 | 8
    d_size=None,                 # discriminator size (default: same as G)
    resume=None,                 # native .pt or official gat-*.pt to fine-tune from
    resume_state=True,           # resuming a ganplay run checkpoint: also restore kimg counter + optimizers
    data=None,                   # latents .npy from `ganplay encode`
    use_labels=True,
    max_images=None,
    batch=32,
    kimg=2000,
    lr=2e-4,                     # base lr at width 768; actual lr = lr * 768 / hidden (width-aware scaling)
    betas=[0.0, 0.99],
    weight_decay=0.0,
    grad_clip=1.0,
    ema_decay=0.999,             # per step, as the official code
    r1_gamma=0.1,
    r2_gamma=0.1,
    gp="approx",                 # approx (finite difference, official) | exact (double backward)
    gp_std=0.01,
    augment=dict(policy="color,translation,cutout,flip", prob=1.0),
    mng=True,                    # multi-level noise-perturbed guidance (4 generator scales -> D)
    min_info=0.125,
    grad_checkpointing=False,    # trade compute for memory (needed for L / XL on 12 GB)
    transfer=dict(freeze_d=0,    # first N D blocks (input side, x_embedder counts as one) frozen
                  freeze_g_blocks=0,  # first N generator blocks frozen
                  train_g="all"),     # all | mod (only mapping, class embedding, adaLN + final layers)
    amp=True,                    # bf16 autocast (official: mixed_precision=bf16)
    tf32=True,
    workers=2,
    seed=0,
    device="cuda",
    run_dir="runs",
    vae="sd-vae-ft-mse",
    sample_psi=0.7,              # ganplay convention: 1 = no truncation (official psi = 1 - this)
    log_every_kimg=1,
    sample_every_kimg=20,
    latest_every_kimg=10,        # refresh checkpoints/latest.pt this often (cheap insurance for resume)
    snapshot_every_kimg=100,
    keep_snapshots=3,
    grid_size=32,
    fid=dict(every_kimg=0, num_gen=5000, data=None),  # data: pixel zip for real stats (default: latent source)
)


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def _infinite(loader):
    while True:
        yield from loader


def load_gat(path: str, device="cpu"):
    """Native ganplay .pt (family gat) or an official GAT checkpoint -> checkpoint.Loaded."""
    return checkpoint.load(path, device=device)


def apply_gat_freezing(G, D, freeze_d=0, freeze_g_blocks=0, train_g="all", verbose=True):
    frozen = []
    for name in D.blocks_input_to_output()[:freeze_d]:
        D.get_submodule(name).requires_grad_(False)
        frozen.append(f"D.{name}")
    for i in range(freeze_g_blocks):
        G.blocks[i].requires_grad_(False)
        frozen.append(f"G.blocks.{i}")
    if train_g == "mod":
        G.requires_grad_(False)
        for m in [G.y_embedder, G.latent_embedder, G.final_layers] + [b.adaLN_modulation for b in G.blocks]:
            m.requires_grad_(True)
        frozen.append("G.(attn, mlp)")
    elif train_g != "all":
        raise ValueError(f"transfer.train_g must be all | mod, got {train_g}")
    n = lambda m, t: sum(p.numel() for p in m.parameters() if p.requires_grad or not t)  # noqa: E731
    if verbose and frozen:
        print("  frozen:", ", ".join(frozen))
        print(f"  trainable params  G {n(G, True) / 1e6:.2f}M / {n(G, False) / 1e6:.2f}M"
              f"   D {n(D, True) / 1e6:.2f}M / {n(D, False) / 1e6:.2f}M")


class GATTrainer:
    def __init__(self, cfg: dict):
        self._early = EarlyCapture()
        try:
            self._init(cfg)
        finally:
            self._preamble = self._early.stop()

    def _init(self, cfg: dict):
        self.cfg = cfg = merge(DEFAULTS, cfg)
        if not cfg["data"]:
            raise ValueError("config needs `data:` (latents .npy from `python -m ganplay encode`)")
        self.device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = cfg["tf32"]
        torch.backends.cudnn.allow_tf32 = cfg["tf32"]
        set_seed(cfg["seed"])
        self.dataset = LatentDataset(cfg["data"], use_labels=cfg["use_labels"], max_size=cfg["max_images"])
        n_cls = max(self.dataset.c_dim, 1)
        res = self.dataset.resolution

        self.cur_nimg = 0
        self._resume_extra = {}
        self._resume_run_dir = None
        if cfg["resume"]:
            print(f"Loading {cfg['resume']} ...")
            L = load_gat(cfg["resume"])
            if cfg["resume_state"] and (L.extra.get("opt_G") is not None or run_dir_of(cfg["resume"])):
                self._resume_extra = L.extra
                self.cur_nimg = L.cur_nimg
                self._resume_run_dir = run_dir_of(cfg["resume"])
            self.G_kwargs, self.D_kwargs, self.G, self.D, self.G_ema = L.G_kwargs, L.D_kwargs, L.G, L.D, L.G_ema
            if self.D is None:
                print("  checkpoint has no D -> fresh discriminator")
                _, self.D_kwargs = gat.preset(res, cfg["d_size"] or f"{self.G_kwargs['size']}/"
                                              f"{self.G_kwargs['patch_size']}", c_dim=self.G.num_classes)
                self.D = gat.GATDiscriminator(**self.D_kwargs)
            if self.G.num_classes != n_cls:
                self.G_kwargs, self.D_kwargs = gat.adapt_classes(self.G, self.D, self.G_kwargs, self.D_kwargs, n_cls)
                self.G_ema.y_embedder.embedding_table = copy.deepcopy(self.G.y_embedder.embedding_table)
                self.G_ema.num_classes = self.G_ema.c_dim = n_cls
                self.G_ema.w_avg = self.G.w_avg.clone()
            if self.D.z_dim:  # official D carries a DINOv2 projection head; unused without the encoder
                self.D.proj.requires_grad_(False)
        else:
            self.G_kwargs, self.D_kwargs = gat.preset(res, cfg["size"], c_dim=n_cls, d_size=cfg["d_size"])
            if not cfg["mng"]:
                self.D_kwargs["num_scales"] = 1
            self.G = gat.GATGenerator(**self.G_kwargs)
            self.D = gat.GATDiscriminator(**self.D_kwargs)
            self.G_ema = copy.deepcopy(self.G)
        if self.G.input_size != self.dataset.latent_resolution:
            raise ValueError(f"model latent {self.G.input_size} != data latent {self.dataset.latent_resolution}")
        for m in (self.G, self.D):
            m.grad_checkpointing = cfg["grad_checkpointing"]
        for m in (self.G, self.D, self.G_ema):
            m.to(self.device)
        self.G_ema.eval().requires_grad_(False)
        apply_gat_freezing(self.G, self.D, **cfg["transfer"])

        self.lr_g = cfg["lr"] * 768 / self.G.hidden_size
        self.lr_d = cfg["lr"] * 768 / self.D.hidden_size
        opt = lambda m, lr: torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr,  # noqa: E731
                                              betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"], eps=1e-8)
        self.opt_G, self.opt_D = opt(self.G, self.lr_g), opt(self.D, self.lr_d)
        if self._resume_extra:
            try:
                if "opt_G" not in self._resume_extra:
                    raise KeyError("checkpoint predates optimizer saving")
                self.opt_G.load_state_dict(self._resume_extra["opt_G"])
                self.opt_D.load_state_dict(self._resume_extra["opt_D"])
            except (ValueError, KeyError) as e:
                print(f"  optimizer state not restored ({e}); fresh AdamW moments")
            print(f"  resumed run state: {self.cur_nimg / 1000:.1f} kimg")
        self.loss = GATLoss(self.G, self.D, r1_gamma=cfg["r1_gamma"], r2_gamma=cfg["r2_gamma"], gp=cfg["gp"],
                            gp_std=cfg["gp_std"], policy=cfg["augment"]["policy"], aug_prob=cfg["augment"]["prob"],
                            mng=cfg["mng"], min_info=cfg["min_info"])
        self._codec = None

    # ------------------------------------------------------------------------
    def codec(self):
        if self._codec is None:
            from ..diffusion.vae import LatentCodec, load_vae
            from ..zoo import resolve
            dt = torch.float16 if self.device.type == "cuda" else torch.float32
            self._codec = LatentCodec(load_vae(resolve(self.cfg["vae"]), device=self.device, dtype=dt), style="sd")
        return self._codec

    def _batch(self, it):
        x, c = next(it)
        x = sample_posterior(x.to(self.device, non_blocking=True))
        c = c.to(self.device, non_blocking=True)
        if c.shape[1] == 0:
            c = torch.zeros(x.shape[0], dtype=torch.long, device=self.device)
        return x, c

    @torch.no_grad()
    def _update_ema(self):
        d = self.cfg["ema_decay"]
        for pe, p in zip(self.G_ema.parameters(), self.G.parameters()):
            pe.lerp_(p.detach(), 1 - d)
        for be, b in zip(self.G_ema.buffers(), self.G.buffers()):
            be.copy_(b)

    @torch.no_grad()
    def _samples(self, path, psi=None):
        psi = self.cfg["sample_psi"] if psi is None else psi
        lat = []
        for z, c in zip(self.grid_z.split(16), self.grid_c.split(16)):
            with self._amp():
                lat.append(self.G_ema(z, c, truncation_psi=1 - psi).float())
        save_grid(self.codec().decode(torch.cat(lat)), path, nrow=self.grid_nrow)

    def _amp(self):
        if self.cfg["amp"] and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast("cpu", enabled=False)

    def _snapshot(self, latest_only=False):
        ck = os.path.join(self.run_dir, "checkpoints")
        args = (self.G, self.D, self.G_ema, self.G_kwargs, self.D_kwargs)
        kw = dict(cur_nimg=self.cur_nimg, config=self.cfg,
                  extra=dict(class_names=self.dataset.class_names, vae=self.cfg["vae"],
                             opt_G=self.opt_G.state_dict(), opt_D=self.opt_D.state_dict()))
        path = os.path.join(ck, f"snapshot-{self.cur_nimg // 1000:06d}.pt")
        checkpoint.save(os.path.join(ck, "latest.pt"), "gat", *args, **kw)
        if latest_only:
            return os.path.join(ck, "latest.pt")
        checkpoint.save(path, "gat", *args, **kw)
        snaps = sorted(glob.glob(os.path.join(ck, "snapshot-*.pt")))
        for old in snaps[:-self.cfg["keep_snapshots"]] if self.cfg["keep_snapshots"] else []:
            os.remove(old)
        return path

    def _fid(self):
        from ..data import ImageDataset
        from ..metrics.fid import compute_fid
        src = self.cfg["fid"]["data"] or self.dataset.source
        ds = ImageDataset(src, resolution=self.dataset.resolution, use_labels=True)
        Gp = gat.PixelGenerator(self.G_ema, self.codec())
        return compute_fid(Gp, "gat", ds, num_gen=self.cfg["fid"]["num_gen"], device=self.device)

    # ------------------------------------------------------------------------
    def run(self):
        cfg = self.cfg
        stem = os.path.splitext(os.path.basename(cfg["data"]))[0]
        name = cfg["name"] or f"gat-{self.G_kwargs.get('size') or 'custom'}-{stem}"
        self.run_dir = self._resume_run_dir or next_run_dir(cfg["run_dir"], name)
        with ConsoleLog(self.run_dir, preamble=self._preamble):
            if self._resume_run_dir:
                print(f"Continuing run {self.run_dir} from {self.cur_nimg / 1000:.1f} kimg")
            try:
                return self._run()
            except KeyboardInterrupt:
                print("\nInterrupted -> saving checkpoints/latest.pt ...", flush=True)
                self._snapshot(latest_only=True)
                print(f"Saved at {self.cur_nimg / 1000:.1f} kimg. Resume with:\n"
                      f"  python -m ganplay train --config <same config> resume=auto   "
                      f"(or resume={os.path.join(self.run_dir, 'checkpoints', 'latest.pt')})")
                return self.run_dir

    def _run(self):
        cfg = self.cfg
        with open(os.path.join(self.run_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(dict(cfg, resolved=dict(lr_g=self.lr_g, lr_d=self.lr_d, G_kwargs=self.G_kwargs,
                                                   D_kwargs=self.D_kwargs, dataset=self.dataset.describe())),
                           f, sort_keys=False)
        tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(os.path.join(self.run_dir, "tb"))
        except Exception:
            pass

        B = cfg["batch"]
        loader = torch.utils.data.DataLoader(self.dataset, batch_size=B, shuffle=True, drop_last=True,
                                             num_workers=cfg["workers"], pin_memory=True,
                                             persistent_workers=cfg["workers"] > 0)
        it = _infinite(loader)
        g = torch.Generator().manual_seed(cfg["seed"])
        n = cfg["grid_size"]
        ncls = self.G.num_classes
        # grid: one class per column (cycling), different z per row
        self.grid_nrow = min(ncls, 8) if ncls > 1 else None
        self.grid_z = torch.randn([n, self.G.latent_size], generator=g).to(self.device)
        cls = torch.arange(n) % self.grid_nrow if self.grid_nrow else torch.zeros(n, dtype=torch.long)
        if ncls > 8:  # spread the 8 columns over all classes
            cls = (cls * (ncls // 8)) % ncls
        self.grid_c = cls.to(self.device)
        reals, _ = next(iter(torch.utils.data.DataLoader(self.dataset, batch_size=min(n, 16), shuffle=True)))
        save_grid(self.codec().decode(sample_posterior(reals.to(self.device))),
                  os.path.join(self.run_dir, "samples", "reals.png"))
        self._samples(os.path.join(self.run_dir, "samples", "fakes000000.png"))

        print(f"\nRun dir   : {self.run_dir}")
        print(f"Model     : GAT G {count_params(self.G) / 1e6:.1f}M  D {count_params(self.D) / 1e6:.1f}M  "
              f"({self.G_kwargs.get('size')}/{self.G.patch_size}, {ncls} classes, latent {self.G.input_size}^2)")
        print(f"Dataset   : {self.dataset.describe()}")
        print(f"Hparams   : batch={B} lr_g={self.lr_g:.3g} lr_d={self.lr_d:.3g} r1={cfg['r1_gamma']} "
              f"r2={cfg['r2_gamma']} gp={cfg['gp']} mng={cfg['mng']} amp={cfg['amp']}\n")

        total = int(cfg["kimg"] * 1000)
        stats_acc: dict[str, list] = {}
        t_last, nimg_last = time.time(), self.cur_nimg
        s0 = self.cur_nimg
        nxt = dict(log=s0 + cfg["log_every_kimg"] * 1000, sample=s0 + cfg["sample_every_kimg"] * 1000,
                   snap=s0 + cfg["snapshot_every_kimg"] * 1000, fid=s0 + (cfg["fid"]["every_kimg"] or 1e12) * 1000,
                   latest=s0 + cfg["latest_every_kimg"] * 1000)
        clip_d = [p for p in self.D.parameters() if p.requires_grad]
        clip_g = [p for p in self.G.parameters() if p.requires_grad]
        while self.cur_nimg < total:
            real, c = self._batch(it)
            # ---- D step
            for p in clip_d:
                p.requires_grad_(True)
            z = torch.randn([B, self.G.latent_size], device=self.device)
            with self._amp():
                loss_d, s_d = self.loss.d_step(real, c, z)
            self.opt_D.zero_grad(set_to_none=True)
            loss_d.backward()
            if cfg["grad_clip"]:
                s_d["D/grad_norm"] = torch.nn.utils.clip_grad_norm_(clip_d, cfg["grad_clip"]).item()
            self.opt_D.step()
            for p in clip_d:  # G step: gradients flow through D to G, D's own params need none
                p.requires_grad_(False)
            # ---- G step
            z = torch.randn([B, self.G.latent_size], device=self.device)
            with self._amp():
                loss_g, s_g = self.loss.g_step(real, c, z)
            self.opt_G.zero_grad(set_to_none=True)
            loss_g.backward()
            if cfg["grad_clip"]:
                s_g["G/grad_norm"] = torch.nn.utils.clip_grad_norm_(clip_g, cfg["grad_clip"]).item()
            self.opt_G.step()
            self._update_ema()
            self.cur_nimg += B
            for k, v in {**s_d, **s_g}.items():
                stats_acc.setdefault(k, []).append(v)

            done = self.cur_nimg >= total
            if self.cur_nimg >= nxt["log"] or done:
                nxt["log"] += cfg["log_every_kimg"] * 1000
                dt = time.time() - t_last
                spk = dt / max((self.cur_nimg - nimg_last) / 1000, 1e-8)
                t_last, nimg_last = time.time(), self.cur_nimg
                row = {k: sum(v) / len(v) for k, v in stats_acc.items()}
                stats_acc.clear()
                row.update(kimg=self.cur_nimg / 1000, sec_per_kimg=spk,
                           mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if self.device.type == "cuda" else 0)
                print(f"kimg {row['kimg']:8.1f} | D {row.get('D/loss', 0):.3f} G {row.get('G/loss', 0):.3f} | "
                      f"r1 {row.get('D/r1', float('nan')):.3g} r2 {row.get('D/r2', float('nan')):.3g} | "
                      f"{spk:.1f} s/kimg | {row['mem_gb']:.1f} GB", flush=True)
                with open(os.path.join(self.run_dir, "log.jsonl"), "a") as f:
                    f.write(json.dumps(row) + "\n")
                if tb:
                    for k, v in row.items():
                        tb.add_scalar(k, v, self.cur_nimg // 1000)
            if self.cur_nimg >= nxt["sample"] or done:
                nxt["sample"] += cfg["sample_every_kimg"] * 1000
                self._samples(os.path.join(self.run_dir, "samples", f"fakes{self.cur_nimg // 1000:06d}.png"))
            if self.cur_nimg >= nxt["snap"] or done:
                nxt["snap"] += cfg["snapshot_every_kimg"] * 1000
                nxt["latest"] = self.cur_nimg + cfg["latest_every_kimg"] * 1000
                print(f"  snapshot -> {self._snapshot()}")
            elif cfg["latest_every_kimg"] and self.cur_nimg >= nxt["latest"]:
                nxt["latest"] += cfg["latest_every_kimg"] * 1000
                self._snapshot(latest_only=True)
            if self.cur_nimg >= nxt["fid"] or (done and cfg["fid"]["every_kimg"]):
                nxt["fid"] += cfg["fid"]["every_kimg"] * 1000
                fid = self._fid()
                print(f"  FID{cfg['fid']['num_gen'] // 1000}k = {fid:.2f}")
                with open(os.path.join(self.run_dir, "log.jsonl"), "a") as f:
                    f.write(json.dumps({"kimg": self.cur_nimg / 1000, "fid": fid}) + "\n")
                if tb:
                    tb.add_scalar("fid", fid, self.cur_nimg // 1000)
        if tb:
            tb.close()
        print(f"\nDone. Results in {self.run_dir}")
        return self.run_dir


def train(cfg: dict):
    return GATTrainer(cfg).run()
