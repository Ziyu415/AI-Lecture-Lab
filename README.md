<div align="center">

# AI-Lecture-Lab

**An interactive, 3Blue1Brown-inspired visual sandbox for understanding AI — from Linear Regression to Modern LLMs, Diffusion, and Medical Foundation Models.**

[![License: MIT](https://img.shields.io/badge/License-MIT-34D399.svg)](LICENSE)
[![Engine: Godot 4.6+](https://img.shields.io/badge/Godot-4.6+-38BDF8.svg)](https://godotengine.org/)
[![Labs: 30 Interactive](https://img.shields.io/badge/Labs-5%20Acts%20%C2%B7%2030%20Labs-A78BFA.svg)](#curriculum-overview-5-acts--30-interactive-labs)
[![Language: EN / 中文](https://img.shields.io/badge/Language-English%20%7C%20%E4%B8%AD%E6%96%87-FBBF24.svg)](README_zh.md)

**English** | [简体中文](README_zh.md)

</div>

---

## Story & Design Philosophy

**AI-Lecture-Lab** originally began as an intuitive, visual AI & HCI primer for colleagues at a **School of Design** — built with the belief that understanding modern AI should feel like exploring an interactive design tool rather than wading through walls of static equations or boilerplate Python code.

As I later relocated to a **Medical Foundation Models** research group, the curriculum naturally expanded from foundational machine learning and neural networks all the way to modern Transformer internals, Large Language Models, Multimodal VLMs, Diffusion / Flow Matching, and real-world **clinical & medical imaging scenarios** (chest CT nodules, U-Net Dice segmentation, EGFR L858R Hybrid RAG, 3D CT volumetric Tubelets, MedSAM prompt segmentation, and Pathology WSI Attention-MIL).

Every single visualization is rendered **100% procedurally in Godot 4** (pure GDScript CPU math, custom shaders, 2D vector glow rendering, and embedded 3D `SubViewport`s) — **zero external art assets, zero Python environments, and zero GPU/CUDA requirements**, so anyone can unzip and run it smoothly on a regular laptop or classroom projector.

---

## Key Highlights

- **5 Acts · 30 Interactive Visual Labs**: Hands-on sliders, draggable data points & probes, clickable attention/routing nodes, embedded 3D loss surfaces & 3D→2D PCA, and a built-in **`▶ Auto Demo`** button in every single lab.
- **Classroom & Lecture Ready**:
  - **Persistent Live Formula Dock**: Standard international mathematical notation with live numeric substitution, symbol-highlight pulses, and a `?` breakdown modal.
  - **Non-Intrusive `?` Teaching Popups**: Clean, clutter-free controls paired with circular `?` badges (hover for quick intuition, click for structured teaching explanations).
  - **Presentation Focus Mode (`P`)**, **Fullscreen (`F11`)**, **Projector Font Scaling (`+/-`)**, and **Preset + Custom Resolution (`W × H`)** support.
- **Instant Bilingual Switching (English Default / Simplified Chinese)**: Built-in startup language picker and one-click top-bar **`EN/中`** toggle that switches UI, canvas annotations, formula legends, and teaching popups live without restarting.
- **Zero Dependencies**: Pure Godot 4.7+ project with no external plugins, model weights, or Python runtime required.

---

## Curriculum Overview (5 Acts · 30 Interactive Labs)

### Act I · Foundations, Information Theory & Unsupervised Learning (7 Labs)
| # | Lab | Interactive Concepts |
| :-: | :--- | :--- |
| `1.1` | **Supervised Learning** | Draggable train/test points, least-squares error boxes, polynomial overfitting & L2 Ridge penalty $\lambda$ |
| `1.2` | **3D Gradient Descent** | Embedded 3D loss landscape (`SubViewport`), learning rate $\eta$, SGD vs Momentum vs Adam race |
| `1.3` | **Activation Functions Zoo** | Sigmoid / Tanh / ReLU / LeakyReLU / GELU / SiLU curves, draggable tangent probe $x$, exact $f'(x)$ & 10-layer gradient survival meter |
| `1.4` | **Nonlinearity & Space Folding** | Live-trained MLP on XOR/Circles/Moons, probability contour heatmap & continuous 2D space folding animation |
| `1.5` | **Backpropagation** | 4-stage animated learning loop (`Forward → Loss → Backprop → Update`), clickable edge Chain-Rule Microscope & live metrics |
| `1.6` | **Distributions & Divergences** | Interactive 1D $P(x)$ vs draggable $Q(x)$, Cross-Entropy, Forward vs Reverse KL asymmetry, JS saturation & Wasserstein-1 CDF area |
| `1.7` | **Unsupervised Learning** | K-Means Voronoi animated iteration, 2D→1D PCA projection & rotatable 3D→2D PCA `SubViewport` |

### Act II · Vision, Sequence, Generative & Architecture Pillars (5 Labs)
| # | Lab | Interactive Concepts |
| :-: | :--- | :--- |
| `2.1` | **Convolutional Neural Networks** | Paintable medical nodule slice, editable $3\times 3$ kernel, sliding receptive field rays, Stride / Padding / ReLU / Max Pooling |
| `2.2` | **RNN & LSTM** | Clinical sequence unrolling, Vanilla RNN BPTT vanishing/exploding gradients vs LSTM Cell-State Highway $C_t$ |
| `2.3` | **Variational Autoencoders (VAE)** | Interactive 2D latent space $(z_1, z_2)$, $\beta$-KL tradeoff (AE dead zones vs smooth manifold vs posterior collapse) & reparameterization |
| `2.4` | **Generative Adversarial Networks** | Live-trained 1D GAN ($G$ vs $D$ Adam game), gradient push arrows, Nash equilibrium $D(x)\equiv 0.5$ & mode collapse |
| `2.5` | **ResNet · Normalization · U-Net** | Medical U-Net Skip Connections & Dice score, ResNet vs Plain Net depth gradients, and 3D tensor slices for BN / LN / IN |

### Act III · Attention & Modern Transformer Architecture (6 Labs)
| # | Lab | Interactive Concepts |
| :-: | :--- | :--- |
| `3.1` | **Self-Attention & Scaling** | Clinical Q/K/V attention arcs, $N\times N$ heatmap & $1/\sqrt{d_k}$ toggle demonstrating Softmax saturation at high $d_k$ |
| `3.2` | **Multi-Head & Transformer Block** | 4 specialized clinical attention heads + vertical Pre-LN vs Post-LN residual block & FFN dataflow |
| `3.3` | **Positional Encoding & RoPE** | Multi-frequency 2D RoPE rotation clocks proving exact shift invariance $\Delta$, relative decay curve & Sinusoidal PE |
| `3.4` | **Pretraining Paradigms** | Side-by-side GPT Causal Mask ($-\infty$), BERT Bidirectional MLM & T5 Encoder-Decoder Cross-Attention |
| `3.5` | **Context Wall & Efficient Attention** | $O(N^2)$ HBM wall (512 → 128K WSI), FlashAttention SRAM Tiling + exact Online Softmax, Sparse / Mamba SSM & MHA→GQA→MQA→MLA |
| `3.6` | **Mixture of Experts (MoE)** | Clinical Top-K sparse routing, DeepSeekMoE Shared Expert & Load Balancing Loss $L_{\text{aux}}$ toggle demonstrating Expert Collapse |

### Act IV · Large Language Models, Alignment & Deployment (6 Labs)
| # | Lab | Interactive Concepts |
| :-: | :--- | :--- |
| `4.1` | **BPE & Clinical Embeddings** | Step-by-step Byte-Pair subword merges, rare medical term tokenization cost & 2D clinical vector arithmetic |
| `4.2` | **Scaling Laws & Test-Time Compute** | Chinchilla Iso-FLOPs $N$ vs $D$ power-law U-curve ($D^*\approx 20N^*$) & slow-thinking CoT / Best-of-K clinical accuracy scaling |
| `4.3` | **LoRA & Quantized Deployment** | Frozen $W_0$ + low-rank $(B\cdot A)$ bottleneck vs rank $r$, plus FP16 / INT8 / INT4(NF4) / INT2 quantization & local hospital GPU VRAM fit |
| `4.4` | **SFT, DPO & GRPO Alignment** | Clinical STEMI safety alignment across Pretrain → SFT → DPO, KL tether $\beta$ (Reward Hacking) & critic-free GRPO group advantage |
| `4.5` | **Autoregressive Decoding & KV Cache** | Live Temperature / Top-k / Top-p nucleus reshaping + entropy, and Prefill / Decode $O(T^2)$ vs $O(T)$ KV Cache speedup |
| `4.6` | **RAG & Hallucination Suppression** | 2D medical knowledge base vector space, Dense vs BM25 vs Hybrid-RRF (`EGFR L858R` rescue case) & RAG ON/OFF hallucination meter |

### Act V · Multimodal Foundation Models & Diffusion (6 Labs)
| # | Lab | Interactive Concepts |
| :-: | :--- | :--- |
| `5.1` | **ViT & 3D Medical Voxels** | 2D CT Patchify ($P$ vs $O(N^2)$ cost explosion) & 3D CT volumetric Tubelet tokenization |
| `5.2` | **Vision SSL: MAE & DINOv2** | MAE masking ratio inverted-U (`15%` cheating vs `75%` sweet spot) & DINOv2 EMA self-distillation emerging zero-label lesion attention |
| `5.3` | **CLIP / BiomedCLIP** | Symmetric $N\times N$ image-report InfoNCE matrix, shared unit-circle alignment & zero-shot clinical diagnosis |
| `5.4` | **Vision-Language Models (VLM)** | Vision Encoder → Projector (Linear MLP vs Q-Former compression) → LLM, click generated report words to illuminate lesion patches |
| `5.5` | **MedSAM & Pathology WSI-MIL** | Interactive +/- point & box promptable CT segmentation with multi-mask IoU, plus Weakly-Supervised WSI Attention-MIL vs Mean Pooling |
| `5.6` | **Diffusion & Flow Matching** | DDPM forward noising / reverse denoising + CFG guidance $w$, and curved SDE DDPM vs straight ODE Flow Matching (DiT) |

---

## Quick Start

### Option A · Download Portable Release (Windows 64-bit, No Setup Required)
1. Go to the [**Releases**](https://github.com/Ziyu415/AI-Lecture-Lab/releases) page.
2. Download `AI-Lecture-Lab-v1.0.0-win64.zip` and extract it.
3. Double-click `AI-Lecture-Lab.exe` to launch immediately.

> *Prebuilt binaries are currently provided for **Windows 64-bit**. macOS and Linux users can run the project directly from source via Option B below.*

### Option B · Run from Source (Godot 4.6+)
```bash
git clone https://github.com/Ziyu415/AI-Lecture-Lab.git
```
1. Open [**Godot Engine 4.6+**](https://godotengine.org/) (Forward+ / Standard).
2. Click **Import** and select `project.godot`.
3. Press **`F5`** to run.

---

## Classroom Controls & Shortcuts

| Shortcut / Control | Action |
| :--- | :--- |
| `1` – `7` | Switch between labs within the current Act |
| `[` / `]` | Switch to Previous / Next Act |
| `Space` | Advance one didactic step in the current lab |
| `R` | Reset the current lab to its default state |
| `P` | Toggle Presentation Focus Mode (hide/show sidebar) |
| `F11` | Toggle Fullscreen (recommended for classroom projectors) |
| `+` / `-` | Increase / decrease projector UI & formula font scale |
| Top bar **`EN/中`** | Open Language Selection screen (switch English ↔ Chinese live) |
| Top bar **`Display`** | Preset resolutions, **Custom Resolution (`W × H`)**, fullscreen & font scale |

---

## Project Structure

```text
AI-Lecture-Lab/
├── project.godot               # Godot 4.7 project config & autoloads (Palette, I18n, HelpSystem)
├── scenes/
│   ├── main.tscn               # Root presentation shell scene
│   └── labs/                   # 30 standalone lab scenes (Acts I–V)
├── scripts/
│   ├── core/                   # main_shell, lab_base, palette, formula_dock, help_system, i18n
│   └── labs/                   # 30 procedural interactive labs + 3D SubViewport views
└── shaders/                    # Anti-aliased space grid & 3D matte loss surface shaders
```

---

## License

This project is open-sourced under the [MIT License](LICENSE). Educators, designers, students, and researchers are welcome to use, adapt, and present it freely in lectures and workshops.
