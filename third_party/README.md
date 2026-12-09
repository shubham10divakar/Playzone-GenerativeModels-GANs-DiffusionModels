# third_party/ — official reference implementations

Git submodules (shallow), pinned to upstream commits. Get them with:

```bash
git submodule update --init --depth 1          # all
git submodule update --init --depth 1 third_party/stylegan3   # just one
```

| Folder | Paper | Why it's here | Native in `ganplay`? |
|---|---|---|---|
| `stylegan3/` | Alias-Free GAN (NeurIPS'21) | SG3-T / SG3-R + its `networks_stylegan2.py` | SG2: ✅ · SG3: ⏳ roadmap |
| `stylegan2-ada-pytorch/` | Training GANs with Limited Data (NeurIPS'20) | ADA reference, original SG2 pickles | ✅ (StyleGAN2 + ADA-style aug) |
| `stylegan-xl/` | StyleGAN-XL (SIGGRAPH'22) | ImageNet-scale, projected D + classifier guidance | ⏳ roadmap |
| `projected-gan/` | Projected GANs Converge Faster (NeurIPS'21) | Pretrained-feature discriminators, FastGAN G | ⏳ roadmap |
| `R3GAN/` | The GAN is dead; long live the GAN! (NeurIPS'24) | Modern minimal baseline | ✅ (weight-compatible) |
| `gigagan-pytorch/` | GigaGAN (CVPR'23), unofficial (lucidrains) | Large-scale text-to-image / upsampler GAN | ⏳ roadmap |
| `GAT/` | Scalable GANs with Transformers (ICML'26) | SOTA one-step transformer GAN, MNG, approx. R1/R2 | ✅ (bit-identical) |
| `edm2/` | Analyzing and Improving the Training Dynamics of Diffusion Models (CVPR'24) | MP-UNet, power-function / post-hoc EMA, autoguidance | ✅ (weight-compatible) |
| `DiT/` | Scalable Diffusion Models with Transformers (ICCV'23) | Latent diffusion transformer, adaLN-Zero | ✅ (weight-compatible) |
| `SiT/` | Scalable Interpolant Transformers (ECCV'24) | Flow-matching / interpolant training of the DiT network | ✅ (weight-compatible) |

## Running the official code

The NVIDIA-lineage repos (stylegan3, stylegan2-ada, stylegan-xl, projected-gan, R3GAN)
JIT-compile custom CUDA ops (`bias_act`, `upfirdn2d`, `filtered_lrelu`). That needs:

* **Linux** (easiest) or **Windows + Visual Studio Build Tools (MSVC)** with `cl.exe` on PATH
* a CUDA toolkit matching your PyTorch build, and `ninja`
* older PyTorch versions they were written against (1.9–1.13); newer ones may need small patches

`ganplay`'s native models avoid all of this, so prefer them where available. Data zips made by
`python -m ganplay prepare` use the same format as `dataset_tool.py`, so they work with these repos too.

## Licenses

Each submodule keeps its own license (several NVIDIA repos are **non-commercial**:
NVIDIA Source Code License). `ganplay`'s native code is an independent re-implementation, but
**pretrained NVIDIA weights carry their original licenses**.
