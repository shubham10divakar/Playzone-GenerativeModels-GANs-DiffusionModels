# GAN Playground (`ganplay`)

A playground for **transfer learning with GANs**: load SOTA pretrained generators, look inside them,
sample from them, and **fine-tune them on your own datasets**, all from one CLI.

* **Pure PyTorch, no custom CUDA ops.** NVIDIA's code JIT-compiles kernels (needs MSVC/Linux toolchains).
  Here every op (`upfirdn2d`, `bias_act`, modulated conv, ...) is re-implemented in plain PyTorch, so it
  runs anywhere PyTorch runs (Windows included).
* **Weight-compatible with official checkpoints.** NVIDIA StyleGAN2/ADA pickles and the official
  R3GAN pickles load with `strict=True` into readable native modules.
* **Safe pickle loading.** Official pickles embed and execute Python source when unpickled normally.
  `ganplay.legacy` uses an allowlist unpickler that pulls out weights + kwargs without running any of it.
* **Transfer-learning toolkit:** FreezeD, frozen mapping / coarse blocks, ADA-style adaptive augmentation,
  DiffAugment, EMA, lazy R1, RpGAN + R1 + R2, FID (same Inception weights as the papers).

## Models

| Family | Paper | Native | Pretrained in zoo | Notes |
|---|---|---|---|---|
| **StyleGAN2 (+ADA)** | Karras et al. CVPR'20 / NeurIPS'20 | ✅ train · fine-tune · sample | FFHQ 256/512/1024, CelebA-HQ, LSUN-Dog, AFHQ ×4, MetFaces, BreCaHAD, CIFAR-10 | Best ecosystem for transfer learning |
| **R3GAN** | Huang et al. NeurIPS'24, *"The GAN is dead; long live the GAN!"* | ✅ train · fine-tune · sample | FFHQ 64/256, CIFAR-10 | Modern minimal baseline, very stable |
| StyleGAN3 (T/R) | Karras et al. NeurIPS'21 | ⏳ roadmap | listed (official repo) | alias-free |
| StyleGAN-XL | Sauer et al. SIGGRAPH'22 | ⏳ roadmap | listed (official repo) | ImageNet-scale |
| Projected GAN | Sauer et al. NeurIPS'21 | ⏳ roadmap | listed (official repo) | fast convergence |
| GigaGAN | Kang et al. CVPR'23 | ⏳ roadmap | — | unofficial impl. in `third_party/` |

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
* **Unconditional → conditional** transfer is not automatic yet. Labels are ignored when the checkpoint is unconditional.

`python -m ganplay inspect <ckpt>` lists exactly which blocks `freeze_d` / `freeze_g_blocks` refer to.

## Speed & memory (RTX 3060 12 GB, measured)

| Setup | Batch | Speed | Peak VRAM |
|---|---|---|---|
| StyleGAN2 FFHQ-256 fine-tune, fp32/TF32 | 8 | ~105 s/kimg | ~10 GB |
| R3GAN FFHQ-64 (paper width) fine-tune, bf16 | 24 | ~190 s/kimg | ~9–10 GB |

In practice, a few-shot StyleGAN2 transfer to a new domain shows clearly within ~5 kimg (minutes) and
looks good after 50–150 kimg (1.5–4.5 h). The pure-PyTorch ops are slower than NVIDIA's fused CUDA kernels.
`torch.compile` (needs Triton, e.g. `pip install triton-windows`) is the planned next speed-up.

## Run outputs

```
runs/00003-stylegan2-mydata/
  config.yaml          resolved config (incl. auto hparams, model kwargs, dataset info)
  log.jsonl            losses, R1, ADA p / r_t, s/kimg, GPU mem, FID
  samples/             reals.png, fakes000000.png, fakes000010.png ...  (fixed seeds -> watch the transfer happen)
  checkpoints/         snapshot-XXXXXX.pt (last N kept) + latest.pt
  tb/                  TensorBoard (if installed)
```

Resume/continue from any snapshot: `python -m ganplay train --config ... resume=runs/.../latest.pt`.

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
```

## Repo layout

```
ganplay/
  ops.py               pure-PyTorch upfirdn2d / bias_act / conv2d_resample / modulated_conv2d
  legacy.py            safe reader for NVIDIA-style pickles (weights, kwargs, embedded source)
  checkpoint.py        load .pkl/.pt into native modules; save native checkpoints
  zoo.py               pretrained catalog + downloader
  models/              stylegan2.py, r3gan.py (+ registry & presets in __init__.py)
  data/                dataset (folder/zip, labels), prepare (dataset_tool-compatible), augment (ADA/DiffAugment)
  training/            trainer.py (loop, EMA, logging), losses.py, transfer.py (freezing)
  metrics/             fid.py + inception.py (native port of the FID Inception network)
  explore.py           architecture inspector     sample.py   grids / interpolation / truncation / mixing
  cli.py               `python -m ganplay ...`
configs/               ready-made experiment YAMLs
third_party/           official repos (git submodules)
tests/                 pytest suite
```

## How correctness was checked

* StyleGAN2: official FFHQ-256 weights load strictly and produce clean faces. Fused and unfused modulated
  conv agree to 1e-4 (test suite). Style mixing and truncation behave as in the paper.
* R3GAN: official FFHQ-64 weights load strictly (architecture inferred from tensor shapes) and produce
  clean faces. The runtime conventions (activation without gain, `[1,2,1]` → 4-tap kernel) were checked
  against the official source.
* FID Inception: native port of NVIDIA's `inception-2015-12-05` network, same weights.

## Roadmap

- [ ] StyleGAN3 (T/R) native (filtered lrelu in pure PyTorch), so SG3 checkpoints can be fine-tuned too
- [ ] Projected GAN / StyleGAN-XL discriminators (pretrained EfficientNet/DeiT features), which are strong for small data
- [ ] Unconditional → conditional transfer (new embedding layers), resolution transfer (add/remove blocks)
- [ ] GAN inversion (project real images into W/W+) + latent editing
- [ ] Mixed-precision per block (fp16/bf16 high-res layers) for speed
- [ ] Notebooks: architecture walkthroughs, latent-space exploration

## Credits & licenses

Architectures follow the papers and official code of
[StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch), [StyleGAN3](https://github.com/NVlabs/stylegan3),
[R3GAN](https://github.com/brownvc/R3GAN), [StyleGAN-XL](https://github.com/autonomousvision/stylegan-xl),
[Projected GAN](https://github.com/autonomousvision/projected-gan), and
[DiffAugment](https://github.com/mit-han-lab/data-efficient-gans).
Pretrained weights keep their original licenses (NVIDIA's are **non-commercial**).
