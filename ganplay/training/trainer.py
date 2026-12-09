"""Single-GPU training / fine-tuning loop shared by every family.

Run dir layout (runs/00003-<name>/):
    config.yaml        resolved config
    log.jsonl          one JSON line per log interval
    samples/           fixed-seed G_ema grids (reals.png, fakes000000.png, ...)
    checkpoints/       snapshot-XXXXXX.pt + latest.pt (native format, see ganplay/checkpoint.py)
    tb/                TensorBoard events (if tensorboard is installed)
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
from ..data import ImageDataset
from ..data.augment import Augment
from ..models import build, preset
from ..utils import count_params, next_run_dir, save_grid, set_seed
from .runlog import ConsoleLog, EarlyCapture, run_dir_of
from .losses import build_loss
from .transfer import apply_freezing, make_conditional

DEFAULTS = dict(
    name=None,
    family="stylegan2",          # stylegan2 | r3gan  (ignored when resuming: taken from checkpoint)
    preset="auto",               # see ganplay.models.preset
    resume=None,                 # .pt (native) or .pkl (NVIDIA / R3GAN official) to fine-tune from
    resume_state=True,           # resuming a ganplay run checkpoint: also restore kimg counter, ADA p, optimizers
    data=None,                   # folder or .zip (see `ganplay prepare`)
    resolution=None,             # default: dataset resolution (or checkpoint resolution when resuming)
    use_labels=True,
    conditional=True,            # dataset has labels + unconditional checkpoint -> add class conditioning
    mirror=True,                 # x-flip dataset augmentation
    max_images=None,
    batch=16,
    kimg=500,                    # training length in thousands of real images shown
    lr_g=None,                   # auto: 0.0025 (stylegan2) / 2e-4 (r3gan)
    lr_d=None,
    betas=[0.0, 0.99],
    gamma="auto",                # R1 (+R2) weight. auto: stylegan2 0.0002*res^2/batch ; r3gan 0.00025*res^2
    ema_kimg="auto",             # auto: batch*10/32
    ema_rampup=0.05,
    style_mixing=0.9,            # stylegan2 only
    r1_interval=16,              # stylegan2 lazy regularization
    augment=dict(mode="ada", policy="color,translation,cutout", p=0.0, target=0.6, ada_kimg=100, interval=4),
    transfer=dict(freeze_d=0, freeze_g_mapping=False, freeze_g_blocks=0),
    amp=False,                   # bf16 autocast (Ampere+). Faster, slightly less stable.
    tf32=True,
    workers=2,
    seed=0,
    device="cuda",
    run_dir="runs",
    log_every_kimg=1,
    sample_every_kimg=10,
    latest_every_kimg=10,        # refresh checkpoints/latest.pt this often (cheap insurance for resume)
    snapshot_every_kimg=50,
    keep_snapshots=3,
    grid_size=16,
    fid=dict(every_kimg=0, num_gen=5000),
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


class Trainer:
    def __init__(self, cfg: dict):
        self._early = EarlyCapture()
        try:
            self._init(cfg)
        finally:
            self._preamble = self._early.stop()

    def _init(self, cfg: dict):
        self.cfg = cfg = merge(DEFAULTS, cfg)
        if not cfg["data"]:
            raise ValueError("config needs `data:` (a folder or .zip of images)")
        self.device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = cfg["tf32"]
        torch.backends.cudnn.allow_tf32 = cfg["tf32"]
        torch.backends.cudnn.benchmark = True
        set_seed(cfg["seed"])

        # ---- networks ------------------------------------------------------
        self.cur_nimg = 0
        self._resume_extra = {}
        self._resume_run_dir = None
        if cfg["resume"]:
            print(f"Loading {cfg['resume']} ...")
            L = checkpoint.load(cfg["resume"], device="cpu")
            if cfg["resume_state"] and (L.extra.get("opt_G") is not None or run_dir_of(cfg["resume"])):
                self._resume_extra = L.extra
                self.cur_nimg = L.cur_nimg
                self._resume_run_dir = run_dir_of(cfg["resume"])
            self.family, self.G_kwargs, self.D_kwargs = L.family, L.G_kwargs, L.D_kwargs
            self.G, self.G_ema = L.G, L.G_ema
            if L.D is None:
                print("  checkpoint has no D -> fresh discriminator")
                _, self.D_kwargs = preset(self.family, L.G_ema.img_resolution, cfg["preset"],
                                          c_dim=self.G_kwargs.get("c_dim", 0))
                _, self.D = build(self.family, self.G_kwargs, self.D_kwargs)
            else:
                self.D = L.D
            res = self.G.img_resolution
            if cfg["resolution"] and cfg["resolution"] != res:
                print(f"  NOTE: resolution {cfg['resolution']} != checkpoint {res}; using {res}")
            self.dataset = ImageDataset(cfg["data"], resolution=res, use_labels=cfg["use_labels"],
                                        xflip=cfg["mirror"], max_size=cfg["max_images"])
            src_c = self.G_kwargs.get("c_dim", 0)
            if self.dataset.c_dim and src_c == 0 and cfg["conditional"] and self.family == "stylegan2":
                # unconditional source -> class-conditional target (keeps every pretrained weight)
                self.G, self.D, G_kw, self.D_kwargs, _ = make_conditional(
                    self.family, self.G, self.D, self.G_kwargs, self.D_kwargs, self.dataset.c_dim)
                self.G_ema, _, _, _, _ = make_conditional(self.family, self.G_ema, self.D, self.G_kwargs,
                                                          self.D_kwargs, self.dataset.c_dim, verbose=False)
                self.G_ema.mapping.embed.load_state_dict(self.G.mapping.embed.state_dict())  # same fresh init
                self.G_kwargs = G_kw
        else:
            self.family = cfg["family"]
            self.dataset = ImageDataset(cfg["data"], resolution=cfg["resolution"], use_labels=cfg["use_labels"],
                                        xflip=cfg["mirror"], max_size=cfg["max_images"])
            res = self.dataset.resolution
            self.G_kwargs, self.D_kwargs = preset(self.family, res, cfg["preset"], c_dim=self.dataset.c_dim)
            self.G, self.D = build(self.family, self.G_kwargs, self.D_kwargs)
            self.G_ema = copy.deepcopy(self.G)
        self.res = res
        self.c_dim = self.G.c_dim
        if self.c_dim and self.dataset.c_dim != self.c_dim:
            raise ValueError(f"model is conditional (c_dim={self.c_dim}) but dataset c_dim={self.dataset.c_dim}")
        if self.dataset.c_dim and not self.c_dim:
            print("  NOTE: dataset has labels but model is unconditional -> labels ignored")

        for m in (self.G, self.D, self.G_ema):
            m.to(self.device)
        self.G_ema.eval().requires_grad_(False)
        self.freeze_summary = apply_freezing(self.family, self.G, self.D, **cfg["transfer"])

        # ---- hyper-parameters ---------------------------------------------
        B = cfg["batch"]
        is_sg2 = self.family == "stylegan2"
        self.lr_g = cfg["lr_g"] or (0.002 if is_sg2 and res >= 1024 else 0.0025 if is_sg2 else 2e-4)
        self.lr_d = cfg["lr_d"] or self.lr_g
        if cfg["gamma"] == "auto":
            self.gamma = 0.0002 * res ** 2 / B if is_sg2 else 0.00025 * res ** 2
        else:
            self.gamma = float(cfg["gamma"])
        self.ema_kimg = B * 10 / 32 if cfg["ema_kimg"] == "auto" else float(cfg["ema_kimg"])

        # ---- loss / optim --------------------------------------------------
        self.augment = Augment(**cfg["augment"]).to(self.device)
        loss_kwargs = dict(style_mixing_prob=cfg["style_mixing"], r1_interval=cfg["r1_interval"]) if is_sg2 else {}
        self.loss = build_loss(self.family, self.G, self.D, self.augment, **loss_kwargs)
        betas = tuple(cfg["betas"])
        self.opt_G = torch.optim.Adam([p for p in self.G.parameters() if p.requires_grad], lr=self.lr_g, betas=betas,
                                      eps=1e-8)
        d_lr, d_betas = self.lr_d, betas
        if is_sg2:  # lazy-regularization correction (StyleGAN2 paper, appendix B)
            ratio = cfg["r1_interval"] / (cfg["r1_interval"] + 1)
            d_lr, d_betas = self.lr_d * ratio, (betas[0] ** ratio, betas[1] ** ratio)
        self.opt_D = torch.optim.Adam([p for p in self.D.parameters() if p.requires_grad], lr=d_lr, betas=d_betas,
                                      eps=1e-8)
        if self._resume_extra:  # continue an interrupted run where it stopped
            ex = self._resume_extra
            try:
                if "opt_G" not in self._resume_extra:
                    raise KeyError("checkpoint predates optimizer saving")
                self.opt_G.load_state_dict(ex["opt_G"])
                self.opt_D.load_state_dict(ex["opt_D"])
            except (ValueError, KeyError) as e:
                print(f"  optimizer state not restored ({e}); fresh Adam moments")
            self.augment.p = float(ex.get("augment_p", self.augment.p))
            print(f"  resumed run state: {self.cur_nimg / 1000:.1f} kimg, ADA p={self.augment.p:.3f}")

    # ------------------------------------------------------------------------
    def _batch(self, it):
        img, c = next(it)
        img = img.to(self.device, non_blocking=True).float() / 127.5 - 1
        c = c.to(self.device, non_blocking=True) if self.c_dim else torch.zeros([img.shape[0], 0], device=self.device)
        return img, c

    @torch.no_grad()
    def _update_ema(self):
        ema_nimg = self.ema_kimg * 1000
        if self.cfg["ema_rampup"]:
            ema_nimg = min(ema_nimg, max(self.cur_nimg, 1) * self.cfg["ema_rampup"])
        beta = 0.5 ** (self.cfg["batch"] / max(ema_nimg, 1e-8))
        for p_ema, p in zip(self.G_ema.parameters(), self.G.parameters()):
            p_ema.copy_(p.detach().lerp(p_ema, beta))
        for b_ema, b in zip(self.G_ema.buffers(), self.G.buffers()):
            b_ema.copy_(b)

    @torch.no_grad()
    def _samples(self, path):
        imgs = []
        for z, c in zip(self.grid_z.split(8), self.grid_c.split(8)):
            imgs.append(self.G_ema(z, c, noise_mode="const") if self.family == "stylegan2" else self.G_ema(z, c))
        save_grid(torch.cat(imgs), path)

    def _snapshot(self, latest_only=False):
        ck_dir = os.path.join(self.run_dir, "checkpoints")
        path = os.path.join(ck_dir, f"snapshot-{self.cur_nimg // 1000:06d}.pt")
        extra = dict(augment_p=self.augment.p, opt_G=self.opt_G.state_dict(), opt_D=self.opt_D.state_dict())
        latest = os.path.join(ck_dir, "latest.pt")
        for p in ([latest] if latest_only else [path, latest]):
            checkpoint.save(p, self.family, self.G, self.D, self.G_ema, self.G_kwargs, self.D_kwargs,
                            cur_nimg=self.cur_nimg, config=self.cfg, extra=extra)
        if latest_only:
            return latest
        snaps = sorted(glob.glob(os.path.join(ck_dir, "snapshot-*.pt")))
        for old in snaps[:-self.cfg["keep_snapshots"]] if self.cfg["keep_snapshots"] else []:
            os.remove(old)
        return path

    def _fid(self):
        from ..metrics.fid import compute_fid
        return compute_fid(self.G_ema, self.family, self.dataset, num_gen=self.cfg["fid"]["num_gen"],
                           device=self.device)

    # ------------------------------------------------------------------------
    def run(self):
        cfg = self.cfg
        data_stem = os.path.splitext(os.path.basename(os.path.normpath(cfg["data"])))[0]
        name = cfg["name"] or f"{self.family}-{data_stem}"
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
            yaml.safe_dump(dict(cfg, resolved=dict(family=self.family, resolution=self.res, lr_g=self.lr_g,
                                                   lr_d=self.lr_d, gamma=self.gamma, ema_kimg=self.ema_kimg,
                                                   G_kwargs=self.G_kwargs, D_kwargs=self.D_kwargs,
                                                   dataset=self.dataset.describe())), f, sort_keys=False)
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

        g = torch.Generator(device="cpu").manual_seed(cfg["seed"])
        n = cfg["grid_size"]
        self.grid_z = torch.randn([n, self.G.z_dim], generator=g).to(self.device)
        if self.c_dim:
            labels = torch.from_numpy(self.dataset.labels)
            self.grid_c = labels[torch.randint(len(labels), [n], generator=g)].to(self.device)
        else:
            self.grid_c = torch.zeros([n, 0], device=self.device)
        reals, _ = self._batch(iter(torch.utils.data.DataLoader(self.dataset, batch_size=n, shuffle=True)))
        save_grid(reals, os.path.join(self.run_dir, "samples", "reals.png"))
        self._samples(os.path.join(self.run_dir, "samples", "fakes000000.png"))

        print(f"\nRun dir   : {self.run_dir}")
        print(f"Family    : {self.family} @ {self.res}px   G {count_params(self.G) / 1e6:.1f}M  "
              f"D {count_params(self.D) / 1e6:.1f}M params")
        print(f"Dataset   : {self.dataset.describe()}")
        print(f"Hparams   : batch={B} lr_g={self.lr_g} lr_d={self.lr_d} gamma={self.gamma:.4g} "
              f"ema_kimg={self.ema_kimg:.3g} augment={cfg['augment']['mode']}\n")

        amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if cfg["amp"] and self.device.type == "cuda" \
            else (lambda: torch.autocast("cpu", enabled=False))
        total = int(cfg["kimg"] * 1000)
        step = 0
        stats_acc: dict[str, list] = {}
        t_last, nimg_last = time.time(), 0
        next_log = next_sample = next_snap = next_fid = self.cur_nimg
        nimg_last = self.cur_nimg
        next_log += cfg["log_every_kimg"] * 1000
        next_sample += cfg["sample_every_kimg"] * 1000
        next_snap += cfg["snapshot_every_kimg"] * 1000
        next_fid += (cfg["fid"]["every_kimg"] or 1e12) * 1000
        next_latest = self.cur_nimg + cfg["latest_every_kimg"] * 1000
        rt = None

        while self.cur_nimg < total:
            # ---- D step ----
            real, real_c = self._batch(it)
            gen_c = real_c[torch.randperm(B, device=self.device)]
            z = torch.randn([B, self.G.z_dim], device=self.device)
            do_reg = self.family != "stylegan2" or step % cfg["r1_interval"] == 0
            with amp_ctx():
                loss_d, s_d, real_logits = self.loss.d_step(real, real_c, z, gen_c, self.gamma, do_reg)
            self.opt_D.zero_grad(set_to_none=True)
            loss_d.backward()
            self.opt_D.step()
            self.augment.accumulate(real_logits)
            if step % cfg["augment"].get("interval", 4) == 0:
                rt = self.augment.update(B) or rt

            # ---- G step ----
            z = torch.randn([B, self.G.z_dim], device=self.device)
            with amp_ctx():
                loss_g, s_g = self.loss.g_step(real, real_c, z, gen_c)
            self.opt_G.zero_grad(set_to_none=True)
            loss_g.backward()
            self.opt_G.step()

            self._update_ema()
            self.cur_nimg += B
            step += 1
            for k, v in {**s_d, **s_g}.items():
                stats_acc.setdefault(k, []).append(v)

            # ---- bookkeeping ----
            done = self.cur_nimg >= total
            if self.cur_nimg >= next_log or done:
                next_log += cfg["log_every_kimg"] * 1000
                dt = time.time() - t_last
                sec_per_kimg = dt / max((self.cur_nimg - nimg_last) / 1000, 1e-8)
                t_last, nimg_last = time.time(), self.cur_nimg
                row = {k: sum(v) / len(v) for k, v in stats_acc.items()}
                stats_acc.clear()
                row.update(kimg=self.cur_nimg / 1000, sec_per_kimg=sec_per_kimg, augment_p=self.augment.p,
                           ada_rt=rt, mem_gb=(torch.cuda.max_memory_allocated() / 2 ** 30)
                           if self.device.type == "cuda" else 0)
                print(f"kimg {row['kimg']:8.1f} | D {row.get('D/loss', 0):.3f} G {row.get('G/loss', 0):.3f} | "
                      f"r1 {row.get('D/r1', float('nan')):.3g} | aug p {row['augment_p']:.3f} | "
                      f"{sec_per_kimg:.1f} s/kimg | {row['mem_gb']:.1f} GB", flush=True)
                with open(os.path.join(self.run_dir, "log.jsonl"), "a") as f:
                    f.write(json.dumps(row) + "\n")
                if tb:
                    for k, v in row.items():
                        if isinstance(v, (int, float)):
                            tb.add_scalar(k, v, self.cur_nimg // 1000)
            if self.cur_nimg >= next_sample or done:
                next_sample += cfg["sample_every_kimg"] * 1000
                self._samples(os.path.join(self.run_dir, "samples", f"fakes{self.cur_nimg // 1000:06d}.png"))
            if self.cur_nimg >= next_snap or done:
                next_snap += cfg["snapshot_every_kimg"] * 1000
                next_latest = self.cur_nimg + cfg["latest_every_kimg"] * 1000
                print(f"  snapshot -> {self._snapshot()}")
            elif cfg["latest_every_kimg"] and self.cur_nimg >= next_latest:
                next_latest += cfg["latest_every_kimg"] * 1000
                self._snapshot(latest_only=True)
            if self.cur_nimg >= next_fid or (done and cfg["fid"]["every_kimg"]):
                next_fid += cfg["fid"]["every_kimg"] * 1000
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
    return Trainer(cfg).run()
