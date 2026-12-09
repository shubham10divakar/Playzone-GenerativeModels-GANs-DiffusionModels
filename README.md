# GAN & Diffusion Playground (`ganplay`)

A playground for **transfer learning with GANs and diffusion models**: load SOTA pretrained generators
(GAT, StyleGAN2, R3GAN, EDM2, DiT, SiT), look inside them, sample from them, and **fine-tune them on your own
datasets**, all from one CLI.

* **Pure PyTorch, no custom CUDA ops.** NVIDIA's code JIT-compiles kernels (needs MSVC/Linux toolchains).
  Here every op (`upfirdn2d`, `bias_act`, modulated conv, ...) is re-implemented in plain PyTorch, so it
  runs anywhere PyTorch runs (Windows included).
* **Weight-compatible with official checkpoints.** NVIDIA StyleGAN2/ADA and EDM2 pickles, the official
  R3GAN pickles, DiT/SiT checkpoints and the Stable Diffusion VAE all load with `strict=True` into readable
  native modules. No `diffusers` / `timm` needed.
* **Safe pickle loading.** Official pickles embed and execute Python source when unpickled normally.
  `ganplay.legacy` uses an allowlist unpickler that pulls out weights + kwargs without running any of it.
* **Transfer-learning toolkit:** FreezeD, frozen mapping / coarse blocks, ADA-style adaptive augmentation,
  DiffAugment, EMA, lazy R1, RpGAN + R1 + R2, FID (same Inception weights as the papers).
  For diffusion: full / conditioning-only / DiffFit-style bias-only / last-N-blocks fine-tuning,
  EDM2 power-function EMA, new-label-set adaptation, CFG and autoguidance.

## SOTA GANs at a glance (Dec 2026)

The strongest GANs are now **one-step transformers trained in SD-VAE latent space**. Class-conditional
ImageNet-256, one generator forward pass, FID-50K (lower is better):

| Rank | Model | Venue | ImageNet-256 FID | Code / weights | In this repo |
|---|---|---|---|---|---|
| 🥇 | **CAT** (Cross-scale Aligned supervision), CAT-H/2 | arXiv May 2026 ([2605.26449](https://arxiv.org/abs/2605.26449)) | **1.56** (60 epochs) | no code yet | — (built on GAT; adds generator cross-scale consistency) |
| 🥈 | **GAT** (Generative Adversarial Transformers), GAT-XL/2 | ICML 2026 ([2509.24935](https://arxiv.org/abs/2509.24935)) | **2.18** (60 epochs) | ✅ [code](https://github.com/hse1032/GAT) + XL/2 weights | ✅ **native, weight-compatible: train · fine-tune · sample** |
| — | StyleGAN-XL | SIGGRAPH 2022 | 2.30 | ✅ | zoo (official repo only) |
| — | R3GAN | NeurIPS 2024 | (ConvNet baseline; FFHQ-256 2.75) | ✅ | ✅ native |

**GAT is the current SOTA GAN with public code**, so it is the default base model here for attention-GAN
research: pure ViT generator + discriminator, any attention variant drops into `ganplay/models/gat.py`'s
`Attention` class, and the S → B → L → XL ladder gives a scaling story.
"NextGAN" (reported Nov 2026, FID 1.36) appears in some summaries, but no paper or code could be found
as of this writing, so it is not listed as verified.

### The GAN landscape (with what's in this repo)

| Tier | Model | Year | Architecture | Best for | Status here |
|---|---|---|---|---|---|
| **1 · Frontier (SOTA)** | **CAT** | 2026 | GAT + cross-scale aligned supervision | best one-step FID | ⏳ waiting for code |
| | **GAT** ⭐ | 2026 | pure ViT G/D, SD-VAE latents, MNG, RpGAN + approx. R1/R2 | SOTA with code; attention research | ✅ **native** (S/B/L/XL, patch 2/4/8) |
| **2 · Large-scale / T2I** | GigaGAN | 2023 | conv + self/cross-attention, ~1B | text-to-image, upsampling | ⏳ (unofficial code in `third_party/`) |
| | StyleGAN-T | 2023 | StyleGAN for text-to-image | fast T2I | — |
| | StyleGAN-XL | 2022 | StyleGAN3 + projected D + classifier guidance | ImageNet-scale conditional | zoo (official repo) |
| **3 · Modern baselines** | **R3GAN** | 2024 | modern ResNet, RpGAN + R1 + R2 | stable from-scratch baseline | ✅ native |
| | LadaGAN | 2024 | linear additive-attention transformer | low compute | — |
| | Projected GAN | 2021 | pretrained-feature D | fast convergence, small data | zoo (official repo) |
| **4 · Workhorses** | **StyleGAN2-ADA** | 2020 | style-based conv G, ADA | transfer learning, limited data | ✅ native (+ uncond → cond transfer) |
| | StyleGAN3 | 2021 | alias-free | equivariant details, video | zoo (official repo) |
| | BigGAN | 2019 | class-conditional conv, big batch | conditional baseline | — |
| **5 · Attention lineage** | SAGAN · TransGAN · ViTGAN · StyleSwin · HiT · GANformer | 2019–22 | self-attention → pure transformers | prior work to cite | — |

For an attention paper: build on **GAT**, compare against **GAT, R3GAN and StyleGAN2(-ADA)**, cite tier 5 as lineage.

## Models

| Family | Paper | Native | Pretrained in zoo | Notes |
|---|---|---|---|---|
| **GAT** ⭐ SOTA | ICML'26, *"Scalable GANs with Transformers"* | ✅ train · fine-tune · sample | GAT-XL/2 ImageNet-256 (`gat-xl-2-256`, 15.3 GB) | Pure-ViT G & D in SD-VAE latent space, 4-scale MNG, one-step. S/2 = 29M G params |
| **StyleGAN2 (+ADA)** | Karras et al. CVPR'20 / NeurIPS'20 | ✅ train · fine-tune · sample | FFHQ 256/512/1024, CelebA-HQ, LSUN-Dog, AFHQ ×4, MetFaces, BreCaHAD, CIFAR-10 | Best ecosystem for transfer learning |
| **R3GAN** | Huang et al. NeurIPS'24, *"The GAN is dead; long live the GAN!"* | ✅ train · fine-tune · sample | FFHQ 64/256, CIFAR-10 | Modern minimal baseline, very stable |
| StyleGAN3 (T/R) | Karras et al. NeurIPS'21 | ⏳ roadmap | listed (official repo) | alias-free |
| StyleGAN-XL | Sauer et al. SIGGRAPH'22 | ⏳ roadmap | listed (official repo) | ImageNet-scale |
| Projected GAN | Sauer et al. NeurIPS'21 | ⏳ roadmap | listed (official repo) | fast convergence |
| GigaGAN | Kang et al. CVPR'23 | ⏳ roadmap | — | unofficial impl. in `third_party/` |

**Diffusion models**

| Family | Paper | Native | Pretrained in zoo | Notes |
|---|---|---|---|---|
| **EDM2** | Karras et al. CVPR'24, *"Analyzing and Improving the Training Dynamics of Diffusion Models"* | ✅ train · fine-tune · sample | ImageNet-64 (pixel) XS–XL, ImageNet-512 (latent) XS–XXL, autoguidance pairs | Magnitude-preserving UNet, forced weight norm, power-function EMA. ImageNet-64 S + autoguidance: FID 1.01 |
| **DiT** | Peebles & Xie ICCV'23, *"Scalable Diffusion Models with Transformers"* | ✅ train · fine-tune · sample | DiT-XL/2 ImageNet 256 & 512 | Latent transformer with adaLN-Zero; DDPM + learned variance; CFG |
| **SiT** | Ma et al. ECCV'24, *"Scalable Interpolant Transformers"* | ✅ train · fine-tune · sample | SiT-XL/2 ImageNet 256 | Same network as DiT, trained with flow matching (velocity); ODE sampler |
| SD-VAE | Rombach et al. CVPR'22 | ✅ encode · decode | `sd-vae-ft-mse`, `sd-vae-ft-ema` | f=8 latent space used by DiT / SiT / EDM2-512 |

The official repos live in [`third_party/`](third_party/README.md) as git submodules for reading the code and,
on a Linux box, running it.

## Setup

```bash
git clone --recurse-submodules <this repo>      # or: git submodule update --init --depth 1
pip install -r requirements.txt                 # install torch for your CUDA first
python -m pytest -q                              # fast CPU tests
```

## Generate something right now

No training needed: pretrained checkpoints download on first use (`checkpoints/`), outputs go wherever `--out` points.
Every face below is generated; none of these people exist.

```bash
python -m ganplay sample stylegan2-ffhq-256 --psi 0.7 --seeds 100-111 --out outputs/stylegan2_faces.png
python -m ganplay sample stylegan2-ffhq-256 --mode interp --psi 0.7 --seeds 100-104 --out outputs/walk.gif
python -m ganplay sample stylegan2-ffhq-256 --mode mix --psi 0.7 --seeds 200-205 --out outputs/style_mixing.png
python -m ganplay sample r3gan-ffhq-64 --seeds 0-31 --out outputs/r3gan_faces.png
```

| StyleGAN2 · FFHQ 256 (ψ = 0.7) | Latent walk | R3GAN · FFHQ 64 |
|---|---|---|
| ![StyleGAN2 faces](docs/images/stylegan2_faces.jpg) | ![latent walk](docs/images/stylegan2_walk.gif) | ![R3GAN faces](docs/images/r3gan_faces.jpg) |

**Style mixing.** Each row keeps its coarse styles (face shape, pose); colour, lighting and skin come from the face atop each column:

![style mixing](docs/images/style_mixing.jpg)

**Fine-tuning in action.** Same seeds before (top) and after only **4 kimg** (~7 min on an RTX 3060) of few-shot
fine-tuning on 300 "sketch" images (`configs/fewshot_stylegan2.yaml`). Identity and pose survive; the domain changes:

![fine-tuning FFHQ to sketches](docs/images/finetune_sketch.jpg)

Knobs:
* `--seeds 0-15` or `--seeds 3,7,42`: the same seed always gives the same image; change seeds to get new ones.
* `--psi`: truncation (StyleGAN2). `1.0` is the most varied; `0.5` gives cleaner, more "average" results.
* `--mode grid | interp | trunc | mix`: image grid, morphing GIF, ψ sweep, style-mixing table.
* `--class-idx N`: pick the class for conditional models (e.g. `stylegan2-cifar10-32`, 0–9).

Other subjects, one command away (each auto-downloads ~300–350 MB):

| Zoo name | Generates |
|---|---|
| `stylegan2-afhqcat-512` · `stylegan2-afhqdog-512` · `stylegan2-afhqwild-512` | cat / dog / wild-animal faces |
| `stylegan2-metfaces-1024` | faces in the style of museum paintings |
| `stylegan2-lsundog-256` | whole dogs in varied scenes |
| `stylegan2-celebahq-256` · `stylegan2-ffhq-512` · `stylegan2-ffhq-1024` | more faces, higher resolution |
| `stylegan2-cifar10-32` · `r3gan-cifar10` | tiny images of 10 classes (`--class-idx 0..9`) |
| `r3gan-ffhq-256` | R3GAN faces at 256 |

### Diffusion models

```bash
# EDM2 ImageNet-64 (pixel space, 560 MB + 250 MB guide net). '-autog' zoo models enable autoguidance.
python -m ganplay sample edm2-img64-s-autog --mode classes --classes 207,88,279,388,417,980 --seeds 0-3

# DiT-XL/2 ImageNet-256 (2.7 GB + 335 MB VAE). --class-idx = ImageNet class, --guidance = CFG scale
python -m ganplay sample dit-xl-256 --class-idx 207 --seeds 0-7 --guidance 4 --num-steps 250
python -m ganplay sample dit-xl-256 --mode process --class-idx 88 --method ddim --num-steps 50   # watch denoising
python -m ganplay sample dit-xl-256 --mode guidance --class-idx 279 --scales 1,2,4,6             # CFG sweep

# SiT-XL/2 (flow matching): Heun ODE, 50 steps by default
python -m ganplay sample sit-xl-256 --class-idx 388 --seeds 0-7
```

Diffusion knobs: `--num-steps` (quality ↔ speed), `--guidance` (CFG for DiT/SiT; autoguidance strength for
EDM2 with `--gnet`), `--method ddpm|ddim` (DiT) / `heun|euler` (SiT). Some ImageNet classes to try:
207 golden retriever, 88 macaw, 279 arctic fox, 388 panda, 417 balloon, 980 volcano, 933 cheeseburger,
972 cliff, 1 goldfish, 963 pizza.

## PlantVillage: class-conditional StyleGAN2-ADA and GAT

Recipe for 38-class PlantVillage (54k leaf images, 152–5.5k per class, 256×256). The same steps work for any
class-per-folder dataset.

```bash
PV="path/to/plantvillage/color"          # one sub-folder per class

# 1. Split FIRST (stratified, seeded). GANs only ever see train; test stays 100% real.
python -m ganplay split "$PV" splits/plantvillage.json --ratios 0.8,0.1,0.1        # 43,445 / 5,430 / 5,430
python -m ganplay prepare "$PV" datasets/plantvillage-train-256.zip --res 256 --labels subdirs \
       --split-file splits/plantvillage.json --split train

# 2a. StyleGAN2-ADA: unconditional FFHQ-256 -> 38-class conditional, ADA on
python -m ganplay train --config configs/plantvillage_stylegan2.yaml

# 2b. GAT: cache SD-VAE latents once (+ mirrored copies), then train GAT-S/2
python -m ganplay encode datasets/plantvillage-train-256.zip datasets/plantvillage-train-256-sdvae.npy
python -m ganplay train --config configs/plantvillage_gat.yaml

# 3. Per-class samples / FID
python -m ganplay sample runs/<run>/checkpoints/latest.pt --class-idx 24 --seeds 0-15 --psi 0.7
python -m ganplay fid runs/<run>/checkpoints/latest.pt --data datasets/plantvillage-train-256.zip
```

* **Unconditional → conditional transfer (StyleGAN2)** is automatic when the data has labels and the
  checkpoint doesn't (`conditional: true`). Every pretrained weight is kept. The mapping network gets a class
  embedding, and the new class columns of its first layer start at zero, so step 0 reproduces the source model
  exactly. D gets a projection head, as in StyleGAN2-ADA's conditional D. One model covers all classes, and rare
  classes borrow features from common ones.
* **GAT fine-tuning:** only GAT-XL/2 (ImageNet) weights are released. `resume: gat-xl-2-256` swaps the 1000
  ImageNet class embeddings for yours. `configs/finetune_gat_xl.yaml` trains only G's modulation path plus
  half of D, with gradient checkpointing, to fit 12 GB; it is experimental. GAT-S/B are trained on your data
  (`configs/plantvillage_gat.yaml`).
* **Synthetic-data sizing:** balance classes up to the largest class (≈5.5k) instead of 2× it. Treat
  1×/1.5×/2× as an ablation, filter samples with a real-data classifier, run a nearest-neighbour memorization
  check on small classes, and report macro-F1 / minority-class recall. Field-image tests (PlantDoc) and
  low-data regimes (10–50 real images per class) are where synthetic data actually shows.

## Quick tour

```bash
# 1. What's available?
python -m ganplay zoo                     # all checkpoints (native + official-only)
python -m ganplay zoo --native

# 2. Look inside a model: per-layer shapes, params, and the blocks you can freeze
python -m ganplay inspect stylegan2-ffhq-256              # zoo name -> auto-download to checkpoints/
python -m ganplay inspect --family r3gan --res 256 --depth 3
python -m ganplay inspect stylegan2-ffhq-256 --dump-source outputs/src   # NVIDIA's embedded source code

# 3. Play with it
python -m ganplay sample stylegan2-ffhq-256 --psi 0.7 --seeds 0-15 --out outputs/grid.png
python -m ganplay sample stylegan2-ffhq-256 --mode interp --seeds 0-5 --out outputs/walk.gif
python -m ganplay sample stylegan2-ffhq-256 --mode mix  --out outputs/style_mixing.png
python -m ganplay sample stylegan2-ffhq-256 --mode trunc --out outputs/truncation.png
python -m ganplay sample r3gan-ffhq-64 --seeds 0-31

# 4. Fine-tune on your data
python -m ganplay prepare path/to/my_images datasets/mydata-256.zip --res 256        # [--labels subdirs]
python -m ganplay train --config configs/finetune_stylegan2.yaml data=datasets/mydata-256.zip
python -m ganplay train --config configs/fewshot_stylegan2.yaml  data=datasets/mydata-256.zip kimg=50 batch=8

# 4b. ...or a diffusion model (same command; the checkpoint picks the trainer)
python -m ganplay inspect edm2-img64-xs-guide                  # incl. trainable params per transfer mode
python -m ganplay train --config configs/finetune_edm2.yaml data=datasets/mydata-64.zip
python -m ganplay train --config configs/finetune_dit.yaml data=datasets/mydata-256.zip transfer.mode=cond

# 5. Evaluate / export
python -m ganplay fid runs/00000-.../checkpoints/latest.pt --data datasets/mydata-256.zip --num 10000
python -m ganplay convert stylegan2-ffhq-256 checkpoints/ffhq256-native.pt
```

Any config key can be overridden on the command line with dotted `key=value`
(`transfer.freeze_d=4 augment.mode=diffaug amp=true`).

## Transfer-learning cheat sheet

| Your dataset | Start from | Recipe |
|---|---|---|
| 10 – 500 images | closest StyleGAN2 checkpoint | `configs/fewshot_stylegan2.yaml`: ADA on, `freeze_d: 4`, `freeze_g_mapping: true`, 50–150 kimg, watch for mode collapse in samples |
| 500 – 5k images | closest StyleGAN2 checkpoint | `configs/finetune_stylegan2.yaml`: ADA on, `freeze_d: 2`, 200–1000 kimg |
| 5k – 50k images | StyleGAN2 or R3GAN | fine-tune (`finetune_*.yaml`) with no freezing, or train R3GAN from scratch (`scratch_r3gan.yaml`) |
| > 50k images | — | from scratch is fine; still start from a checkpoint if the domain is similar (it converges much faster) |

Rules of thumb:

* **Resolution must match the checkpoint.** Prepare data at 256 for `*-256` models, etc.
  (A source checkpoint from a *different* domain still beats random init for most targets.)
* **Pick the closest source domain:** faces → FFHQ/CelebA-HQ; animals → AFHQ/LSUN-Dog; art → MetFaces;
  textures/medical → BreCaHAD or LSUN-Dog (diverse, non-aligned).
* **`gamma` (R1) is the main stability knob.** If D wins too easily / samples blow up, raise it ×2–×10.
* **ADA `p`** is printed in the log. If it saturates near 0.8, the dataset is too small for the
  model: freeze more, or shorten training.
* **Unconditional → conditional** transfer is automatic for StyleGAN2 (`conditional: true`, the default when the
  dataset has labels): see the PlantVillage section. Set `conditional: false` to train unconditionally.

`python -m ganplay inspect <ckpt>` lists exactly which blocks `freeze_d` / `freeze_g_blocks` refer to.

### Diffusion fine-tuning

| Your data | Start from | Recipe |
|---|---|---|
| 64 px, any size | `edm2-img64-xs-guide` (125M) / `edm2-img64-s-autog` (280M) | `configs/finetune_edm2.yaml`: full fine-tune, lr 1e-3, dropout 0.1 for small sets |
| 256 px, < 1k images | `dit-xl-256` / `sit-xl-256` | `configs/finetune_dit.yaml` / `finetune_sit.yaml` with `transfer.mode: bias` (DiffFit-style, 0.5% of weights) |
| 256 px, 1k–50k images | `dit-xl-256` / `sit-xl-256` | `transfer.mode: cond` (adaLN + embeddings) or `last` (`transfer.last_n: 8`), lr 1e-4 |
| > 50k images or a new domain | from scratch | `configs/scratch_edm2.yaml` (pixel < 256 px, latent ≥ 256 px) or `configs/scratch_dit.yaml` (`family: sit` for flow matching) |

* **Labels:** with labels (`prepare --labels subdirs`), a new class embedding is created when the class count
  differs from the checkpoint (DiT/SiT keep 10% label dropout, so CFG still works). Without labels, the model
  trains with the null/zero class.
* **Transfer modes** (`transfer.mode`): `full`, `cond` (noise/class embeddings + per-block modulation),
  `bias` (biases, embeddings, gains, output layer), `last` (last N blocks). Plus regex lists
  `transfer.freeze` / `transfer.train_only` over parameter names. `inspect` prints the trainable count per mode.
* **Memory:** DiT-XL needs about 16 GB for full fine-tuning (weights + Adam + EMA). On 12 GB use `bias`/`cond`/`last`:
  the EMA copies only trainable weights, and gradient checkpointing turns on automatically for L/XL.
* **EMA:** EDM2's power-function EMA (`ema_std: 0.05`) averages over a fixed *fraction* of the run, so it
  works for 5-kimg and 5000-kimg runs alike.

## Speed & memory (RTX 3060 12 GB, measured)

| Setup | Batch | Speed | Peak VRAM |
|---|---|---|---|
| StyleGAN2 FFHQ-256 fine-tune, fp32/TF32 | 8 | ~105 s/kimg | ~10 GB |
| R3GAN FFHQ-64 (paper width) fine-tune, bf16 | 24 | ~190 s/kimg | ~9–10 GB |

In practice, a few-shot StyleGAN2 transfer to a new domain shows clearly within ~5 kimg (minutes) and
looks good after 50–150 kimg (1.5–4.5 h). The pure-PyTorch ops are slower than NVIDIA's fused CUDA kernels.
`torch.compile` (needs Triton, e.g. `pip install triton-windows`) is the planned next speed-up.
Diffusion speed and memory numbers will be added once measured on an idle GPU.

## Run outputs

```
runs/00003-stylegan2-mydata/
  config.yaml          resolved config (incl. auto hparams, model kwargs, dataset info)
  log.jsonl            losses, R1, ADA p / r_t, s/kimg, GPU mem, FID
  samples/             reals.png, fakes000000.png, fakes000010.png ...  (fixed seeds -> watch the transfer happen)
  checkpoints/         snapshot-XXXXXX.pt (last N kept) + latest.pt
  tb/                  TensorBoard (if installed)
  console.log          everything printed to the terminal, appended live (survives crashes / Ctrl+C)
```

**Stop and resume anytime: just rerun the same command.** `train` auto-resumes by default: if a run with
the config's `name` exists in `runs/`, it continues from its `checkpoints/latest.pt` in the **same run folder**
(kimg counter, ADA `p` and optimizer state restored; samples, `log.jsonl` and `console.log` keep appending).
If there is no previous run, it starts fresh (from the config's pretrained `resume:` or from scratch).
Ctrl+C saves `latest.pt` before exiting, and `latest.pt` is also refreshed every `latest_every_kimg` (10).

```bash
python -m ganplay train --config configs/plantvillage_stylegan2.yaml            # start, or continue after Ctrl+C
python -m ganplay train --config configs/plantvillage_stylegan2.yaml kimg=500   # extend a finished run
python -m ganplay train --config configs/plantvillage_stylegan2.yaml auto_resume=false   # force a new run
python -m ganplay train --config configs/plantvillage_stylegan2.yaml resume=runs/00001-sg2-plantvillage-cond/checkpoints/snapshot-000100.pt
```
`kimg` is the total target. `resume_state=false` loads only the weights of `resume:` into a new run.

## Python API

```python
import torch
from ganplay.checkpoint import load
from ganplay.zoo import resolve

L = load(resolve("stylegan2-ffhq-256"), device="cuda")    # .pkl (official) or .pt (native)
G = L.G_ema.eval()
img = G(torch.randn(4, G.z_dim, device="cuda"), None, truncation_psi=0.7)   # [-1, 1], 4x3x256x256
ws = G.mapping(torch.randn(1, 512, device="cuda"), None)                    # W+ latents [1, 14, 512]
img = G.synthesis(ws, noise_mode="const")
print(L.D(img))                                                              # discriminator logits

from ganplay import diffusion
m = diffusion.load(resolve("dit-xl-256"), device="cuda", with_net=False, dtype=torch.bfloat16)
img = m.sample(seeds=range(4), class_idx=207, guidance=4.0, steps=250)      # [-1, 1], 4x3x256x256
z = m.sample(seeds=[0], class_idx=88, return_latents=True)                  # SD-VAE latents 1x4x32x32
e = diffusion.load(resolve("edm2-img64-s-autog"), device="cuda", with_net=False)
g = diffusion.load(resolve("edm2-img64-xs-guide"), device="cuda", with_net=False)
img = e.sample(seeds=range(8), class_idx=980, gnet=g, guidance=1.7)        # autoguidance
D = e.ema(img, torch.full([8], 0.5, device="cuda"), e.labels_for(8, 980, device="cuda"))  # raw denoiser D(x; sigma)
```

## Repo layout

```
ganplay/
  ops.py               pure-PyTorch upfirdn2d / bias_act / conv2d_resample / modulated_conv2d
  legacy.py            safe reader for NVIDIA-style pickles (weights, kwargs, embedded source)
  checkpoint.py        load .pkl/.pt into native modules; save native checkpoints
  zoo.py               pretrained catalog + downloader
  models/              stylegan2.py, r3gan.py, gat.py (+ registry & presets in __init__.py)
  diffusion/           edm2.py (MP-UNet), dit.py (DiT/SiT), vae.py (SD-VAE), samplers.py (EDM Heun, DDPM/DDIM,
                       flow ODE + losses), core.py (load/save/sample), trainer.py, viz.py
  data/                dataset (folder/zip, labels), prepare (dataset_tool-compatible), augment (ADA/DiffAugment),
                       split (stratified train/val/test), latents (SD-VAE latent cache for GAT)
  training/            trainer.py (loop, EMA, logging), losses.py, transfer.py (freezing, uncond -> cond),
                       gat_trainer.py + gat_loss.py (latent GAN: MNG, DiffAugment replay, approx. R1/R2)
  metrics/             fid.py + inception.py (native port of the FID Inception network)
  explore.py           architecture inspector     sample.py   grids / interpolation / truncation / mixing
  cli.py               `python -m ganplay ...`
configs/               ready-made experiment YAMLs
third_party/           official repos (git submodules)
tests/                 pytest suite
```

## How correctness was checked

* GAT: the official `third_party/GAT` networks (imported with tiny timm/einops stubs) and the native port give
  **bit-identical** outputs (max diff 0.0) for G (all 4 MNG scales, truncation, GAN-CFG) and D, at S/2 and B/4
  (`tests/test_gat.py`). Official-format checkpoints load strictly. Loss, MNG noise and DiffAugment were ported
  line by line from `losses/Rp_loss.py`.
* StyleGAN2 uncond → cond: after conversion, the conditional FFHQ-256 generator reproduces the unconditional
  output to within 5e-5 for every class.
* StyleGAN2: official FFHQ-256 weights load strictly and produce clean faces. Fused and unfused modulated
  conv agree to 1e-4 (test suite). Style mixing and truncation behave as in the paper.
* R3GAN: official FFHQ-64 weights load strictly (architecture inferred from tensor shapes) and produce
  clean faces. The runtime conventions (activation without gain, `[1,2,1]` → 4-tap kernel) were checked
  against the official source.
* FID Inception: native port of NVIDIA's `inception-2015-12-05` network, same weights.
* EDM2: official ImageNet-64 XS/S pickles load strictly and sample recognizable class-conditional images
  (incl. autoguidance). Network, sampler, loss and power-EMA were ported line by line from `third_party/edm2`.
* DiT: official DiT-XL/2-256 loads strictly; with the native SD-VAE it samples clean class-conditional images
  (DDPM with learned variance, and DDIM). The SD-VAE's old attention names are remapped automatically.
* SiT: same network as DiT; the flow-matching conventions (x_t = t·x + (1−t)·ε, velocity target, t ∈ [0, 1])
  follow `third_party/SiT/transport`.

## Roadmap

- [ ] StyleGAN3 (T/R) native (filtered lrelu in pure PyTorch), so SG3 checkpoints can be fine-tuned too
- [ ] Projected GAN / StyleGAN-XL discriminators (pretrained EfficientNet/DeiT features), which are strong for small data
- [x] GAT (SOTA transformer GAN) native + fine-tuning; unconditional → conditional transfer (StyleGAN2)
- [ ] CAT cross-scale supervision on top of GAT (when code lands); DINOv2 feature alignment for GAT's D
- [ ] Resolution transfer (add/remove blocks)
- [ ] GAN inversion (project real images into W/W+) + latent editing
- [x] Diffusion: EDM2, DiT, SiT native + fine-tuning (parameter-efficient modes)
- [ ] Diffusion: LoRA fine-tuning of large text-to-image models (FLUX.2 klein, SD3.5, SDXL) via `diffusers`
- [ ] Diffusion: few-step models (consistency / DMD2 / SANA-Sprint), REPA for faster DiT/SiT training
- [ ] Mixed-precision per block (fp16/bf16 high-res layers) for speed
- [ ] Notebooks: architecture walkthroughs, latent-space exploration

## Credits & licenses

Architectures follow the papers and official code of
[StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch), [StyleGAN3](https://github.com/NVlabs/stylegan3),
[R3GAN](https://github.com/brownvc/R3GAN), [StyleGAN-XL](https://github.com/autonomousvision/stylegan-xl),
[Projected GAN](https://github.com/autonomousvision/projected-gan),
[DiffAugment](https://github.com/mit-han-lab/data-efficient-gans), [EDM2](https://github.com/NVlabs/edm2),
[DiT](https://github.com/facebookresearch/DiT), [SiT](https://github.com/willisma/SiT),
[GAT](https://github.com/hse1032/GAT) and the
[Stable Diffusion VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse).
Pretrained weights keep their original licenses: NVIDIA's (StyleGAN, EDM2: CC BY-NC-SA) and DiT's
(CC BY-NC) are **non-commercial**; SiT code is MIT.
