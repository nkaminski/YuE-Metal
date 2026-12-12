# YuE-Metal: Metal-enabled Model Harness & Library for YuE2 Music Generation

A Metal inference harness, runtime manager, and Python library for generating extended, high-fidelity music with the [YuE2](https://github.com/multimodal-art-projection/YuE) (3B) foundation model locally on **Apple Silicon (Metal Performance Shaders / MPS)**, **NVIDIA CUDA**, and **CPU**.

---

## 1. Introduction

[YuE2](https://github.com/multimodal-art-projection/YuE) is a SOTA 3B-parameter music generation system created by the Multimodal Art Projection (M-A-P) team and HKUST. While the upstream repository provides raw research scripts, running long-form inference—especially on non-NVIDIA hardware—is not well supported due to hardcoded CUDA device calls, `MPSAllocator` high-watermark memory aborts, silent context truncation, and audible acoustic chunk seams.

**YuE-Metal** addresses these limitations. It enables creators and researchers to render full-length songs (up to 5+ minutes) in a single continuous solve directly on Apple Silicon M-series hardware, NVIDIA GPUs, or even standard CPUs.

---

## 2. Theory of Operation

YuE2 generates music through a hierarchical four-stage pipeline that bridges symbolic composition, acoustic performance modeling, and continuous physical waveform generation:

```
User Prompt (Style Tags & Structured Lyrics)
   │
   ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 1: Symbolic Score Planning (CoT Language Model)    │
│ Generates editable ABC musical score (tempo, key, notes) │
└──────────────────────────┬───────────────────────────────┘
                           │ score.abc
                           ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 2: Semantic Acoustic Conditioning (25 Hz AR Codes) │
│ Generates vocal timbre, dynamics, and instrument attack  │
└──────────────────────────┬───────────────────────────────┘
                           │ semantic.npy
                           ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 3: Flow Matching ODE Solver (32-Step Vector Field) │
│ Numerically integrates 64-channel continuous latent audio│
└──────────────────────────┬───────────────────────────────┘
                           │ latent.npy
                           ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 4: Causal Convolutional VAE Vocoder                │
│ Tiled decoding into uncompressed 48 kHz 24-bit audio     │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
                     Output track
```

### Stage 1: Symbolic Score Planning (Chain-of-Thought Language Model)
* **What it does:** Uses an autoregressive language model to draft a complete, human-readable musical composition in standard **ABC musical notation** (`score.abc`).
* **Role:** Establishes harmonic key (`K:D#m`), tempo (`Q:1/4=166` BPM), time signature (`4/4`), and splits generation into parallel clefs (`V: Vocal` for melodic syllables and `V: Ins` for rhythm guitar, bass, and instrumental turnarounds).

### Stage 2: Semantic Acoustic Conditioning (Discrete Performance Tokens)
* **What it does:** Reads the symbolic ABC score and generates a sequence of discrete acoustic tokens at an exact rate of **25 tokens per second** (40 milliseconds per frame).
* **Role:** Translates abstract sheet music into vocal mechanics (phonetic vowel length, vocal fold distortion, rasp, breathing) and instrumental articulation (drum transient attack, guitar distortion bite).

### Stage 3: Continuous Flow Matching ODE Solving (Acoustic Latent Synthesis)
* **What it does:** Transforms pure Gaussian white noise into structured 64-channel acoustic latents across up to 9,950 temporal frames using continuous **Flow Matching**.
* **Role:** Rather than adding noise iteratively like diffusion, Flow Matching models a smooth, continuous vector field $\frac{dx}{dt} = v_\theta(x_t, t, \text{score})$. The model numerically integrates this Ordinary Differential Equation (ODE) using a **2nd-order Runge-Kutta (Midpoint) solver in 32 discrete steps** (64 neural network evaluations), deterministically carving audio latents out of random noise.

### Stage 4: Causal Convolutional VAE Vocoder (Waveform Decoding)
* **What it does:** Decodes the continuous $T \times 64$ latent tensor into raw audio using a causal convolutional Variational Autoencoder (VAE).
* **Role:** Processes latents with temporal chunk tiling (`decode_tiled`) and 16-frame halo blending to eliminate boundary clicks, producing pristine **48 kHz 24-bit stereo audio**.

---

## 3. Changes from Upstream Worked Example

The upstream worked example (`examples/generate.py`) was designed as a minimal baseline script for NVIDIA CUDA workstations. When adapted to local workflows and Apple Silicon, numerous failure modes occur. Below is a comprehensive audit of architectural enhancements introduced in **YuE-Metal**:

| Feature / Dimension | Upstream Worked Example (`examples/generate.py`) | YuE-Metal Harness & Library (`yue_metal`) |
| :--- | :--- | :--- |
| **Hardware Selection** | Hardcoded `device="cuda"` (fails immediately on macOS & CPU). | Dynamic `device="auto"`, cleanly routing to `"mps"` on Apple Silicon, `"cuda"` on NVIDIA, or `"cpu"`. |
| **Apple Silicon (MPS) Memory** | No MPS environment configuration. Crashes with `MPSAllocator: out of memory` during ODE flow matching. | Sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` to prevent artificial heap throttling, enables `PYTORCH_ENABLE_MPS_FALLBACK=1`, and aliases `torch.cuda.empty_cache = torch.mps.empty_cache`. |
| **Unified Memory Reclamation** | Keeps autoregressive KV caches and weights in GPU memory during ODE synthesis. | Enables `offload_ar=True` to evacuate LLM modules during Stage 3 flow matching; explicitly invokes `torch.mps.empty_cache()` between pipeline stages. |
| **Attention & Sampling Paths** | Fragile community workarounds spoofed `torch.cuda` or string-replaced attention strings on disk. | Zero monkey-patching: preserves YuE2's native MPS Grouped-Query Attention (GQA) head expansion and deterministic CPU RNG multinomial sampling. |
| **Context & Token Management** | Hardcoded Stage 1 (4,096) and Stage 2 (9,000) token budgets. No protection against the RoPE context window. | Native per-request overrides (`abc_sampling`, `semantic_sampling`) with an in-memory Context Guard that clamps to 24,576 tokens (`--clamp-to-context`) or permits opt-in extrapolation. |
| **The One Solve Rule (Chunk Seams)** | Default parameters trigger multi-chunk acoustic splits at ~5m 54s, creating audible phase clicks at chunk seams. | Calibrated default token budgets (`--score-tokens 8000`, `--song-tokens 8800`) guaranteeing 100% synthesis inside **Chunk 0** with zero chunk seams. |
| **Stage Direction Filtering** | Sings raw header text like `[Verse 1: Driving Rock]` or spoken parenthetical stage cues. | Automatically strips parenthetical directions and normalizes bracketed tags (`[verse]`, `[chorus]`) while preserving instrument solos (`[guitar solo]`, `[synth solo]`). |
| **Mastering & Audio Cleanup** | Leaves raw audio with leading phoneme flutters, awkward intro delays, and abrupt cuts. | Automated post-processing (`yue-clean` and `clean_audio()`) applying anti-pop micro-fades and exporting 24-bit FLAC and 320k MP3 masters. |
| **Library & Programmatic API** | CLI-only script requiring pre-constructed JSON input files. | Full Python library API (`render_song()`, `clean_audio()`, `build_request_payload()`) accepting raw strings or file paths. |

---

## 4. Installation & Setup

### Prerequisites
* **Python 3.10–3.14** (**Python 3.14 recommended**; latest compatible version is preferred automatically). Python 3.15+ is not yet supported because upstream YuE2 pins `torch==2.14.1` (macOS) / `torch==2.10.0` (Linux/Windows), and PyTorch only publishes `torch>=2.15.0` for Python 3.15.
* **macOS** (Apple Silicon M1/M2/M3/M4, 32 GB+ Unified Memory recommended for full takes; 16 GB supported with shorter presets) or **Linux / Windows** with NVIDIA GPU (16 GB+ VRAM).
* System tools: `git`, `git-lfs`, and `ffmpeg`.

```bash
# macOS (Homebrew)
brew install python@3.14 git git-lfs ffmpeg

# Ubuntu / Debian
sudo apt update && sudo apt install -y python3.14 python3.14-venv git git-lfs ffmpeg
```

### Automated Workspace Bootstrap
Run the self-contained environment setup script. It validates prerequisites, auto-selects the latest compatible Python 3.10–3.14 interpreter on `PATH` (preferring `3.14` → `3.13` → `3.12` → `3.11` → `3.10` even if your default `python3` is 3.15+), creates an isolated virtual environment (`.venv_yue`), clones the upstream `YuE` repository, and installs both `YuE` and `yue-metal` in editable mode:

```bash
git clone https://github.com/nkaminski/YuE.git yue-metal
cd yue-metal
python3 -m yue_metal setup
# Optional: specify a Python interpreter explicitly
# python3 -m yue_metal setup --python /opt/homebrew/bin/python3.14

# Activate the environment to use yue-render, yue-clean, and yue-setup:
source .venv_yue/bin/activate
```

### Manual Installation in an Existing Virtual Environment
If you prefer to manage your own Python 3.14 (or 3.10–3.13) virtual environment instead of using `.venv_yue`:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
git clone --depth 1 https://github.com/multimodal-art-projection/YuE.git YuE
pip install -e ./YuE
pip install -e .
```

---

## 5. Quickstart & Usage

### 1. Command-Line Interface (CLI)

Place your musical style prompt in `style.txt` and structured lyrics in `lyrics.txt`:

```bash
# Render using default auto-detected files (style.txt and lyrics.txt):
yue-render
# Or with python module:
# python3 -m yue_metal

# Or run with explicit options and automated mastering:
yue-render \
  -s style.txt \
  -l lyrics.txt \
  --score-tokens 8000 \
  --song-tokens 8800 \
  --clean-master \
  --device auto
```

Outputs are automatically saved into auto-incrementing take directories (`output_take1`, `output_take2`, ...).

### 2. Python Library API

Use YuE-Metal programmatically in your own Python applications, pipelines, or Jupyter notebooks:

```python
import yue_metal

# Render a full song directly from strings or file paths
result = yue_metal.render_song(
    style="Fast Alternative Rock, Electric Guitars, Bass, Driving Drums, 182 BPM. Clean melodic male vocals.",
    lyrics="""
[verse]
Running the kernel with no delay
Stripping the idle threads away
Every priority locked in tight
We take control of the machine tonight

[chorus]
Set the nice to minus twenty, real-time priority
We are riding the wave to escape velocity
One slip of the finger at the point of no return
Watch the server crash and the application burn
""",
    score_tokens=8000,
    song_tokens=8800,
    clean_master=True,       # Automatically master 24-bit FLAC & 320k MP3
    clean_start=0.0,         # Start offset in seconds
    device="auto",           # "auto", "mps", "cuda", or "cpu"
)

print(f"Status: {result['status']}")
print(f"Raw Audio: {result['audio_flac']}")
print(f"Master FLAC: {result['master_flac']}")
print(f"Master MP3: {result['master_mp3']}")
```

### 3. Post-Processing & Audio Mastering (`yue-clean`)

If a generation begins with spoken phoneme flutters, micro-whispers, or requires a clean intro/outro fade:

```bash
# Auto-master the latest take using yue-clean (or python3 -m yue_metal clean):
yue-clean -s 0.0 -f 0.05

# Or trim a leading 17.2s intro pickup and conclude at 311.6s:
yue-clean output_take6/audio.flac 17.2 -e 311.6
```

Exports both 48 kHz 24-bit FLAC (`audio_master_clean.flac`) and CBR 320 kbps MP3 (`audio_master_clean.mp3`).

---

## 6. Track Length Estimation & The One Solve Law

YuE2 generates audio at a deterministic rate:
$$\mathbf{25\text{ semantic tokens} = 1.0\text{ second of audio}}\quad (\mathbf{1{,}500\text{ tokens} = 1.0\text{ minute of audio}})$$

### The One Solve Law
YuE2 computes acoustic Flow Matching ODE chunks according to:
$$\text{Max Single-Chunk Frames} = \frac{24{,}576 - \text{prefix\_tokens} - 3}{2} \approx 8{,}900\text{–}9{,}000\text{ frames}\quad (\approx 5\text{m } 54\text{s})$$

When a song's length exceeds this capacity, the engine splits generation across multiple ODE chunks initialized with independent noise tensors, causing an audible phase pop or acoustic discontinuity at the seam.

**To ensure seamless, continuous audio:**
1. **Target $\le$ 5:30:** Always author song structures targeting $\le$ 5:30 (Chunk 0 capacity). The entire song renders in a single continuous ODE solve without seams.
2. **For Extended 6+ Minute Epics:** Pass `--cot melody` (instead of `--cot full`). Melody-only score planning reduces prefix tokens from ~6,800 to ~3,200, **expanding single-chunk capacity from 5m 54s to 7m 07s (10,686 frames)**.
3. **The Anti-Truncation Law:** Never attempt to shorten a song by simply reducing `--song-tokens`. The autoregressive model does not compress music to fit a smaller token budget; it will simply cut off mid-measure. Always prune the lyrics and maintain a 1,000–1,500 token buffer above the estimated length so the model emits `MUSIC_END` naturally.

### Calibrated Duration Presets

| Target Duration | Section Structure | Total Tokens | CLI Arguments |
| :--- | :--- | :--- | :--- |
| **Radio Edit** (~2:30–3:15) | ~18–22 vocal lines max (`[verse]` $\rightarrow$ `[chorus]` $\rightarrow$ `[verse]` $\rightarrow$ `[chorus]`) | ~3,750–4,800 | `--score-tokens 6000 --song-tokens 5500` |
| **Standard Album Track** (~3:45–4:30) *(Recommended Default)* | ~28–34 lines total (two 6-line verses, two pre-choruses, 3 choruses, 1 solo/bridge) | ~5,600–6,800 | `--score-tokens 8000 --song-tokens 7500` |
| **Full Rock / Single-Solve Max** (~4:45–5:15) | ~40–45 lines total (two verses, two pre-choruses, 3 choruses, bridge, guitar solo, riff) | ~7,100–7,900 | `--score-tokens 8000 --song-tokens 8800` |
| **Progressive Epic** (~5:30–7:00) *(Opt-in)* | Full 12-section arc (55+ lines + extended bridge + extended solo) | ~8,500–10,500 | `--score-tokens 12288 --song-tokens 30000 --cot melody` |

---

## 7. Style Prompt Architecture (`style.txt`)

YuE2's symbolic and acoustic planners are conditioning-sensitive. Format `style.txt` as a single, coherent comma-delimited paragraph following this priority sequence:

```text
[Primary Genre & Dominant Subgenre], [Lead Instruments First], [Rhythm & Bass Foundation], [Production / Secondary Accents], [BPM], [Vocal Delivery & Gender Specifications].
```

### Golden Rules:
1. **Front-Load Lead Instruments:** YuE2 weights the first 3–5 tokens most heavily. Place dominant lead instruments first (e.g. `Heavy Distorted Electric Guitars, Screaming Lead Guitar Solo...`).
2. **Explicit BPM:** Always provide an explicit tempo (e.g. `175 BPM`, `182 BPM`, `128 BPM`).
3. **Keep it Concise (10–15 Words):** Avoid kitchen-sink prompts mixing incompatible genres (e.g. `Darksynth` + `Alternative Rock` + `Pendulum Style`), which dilute attention and trigger synthetic cadences.
4. **No Markdown:** Do not use bullets, quotation marks, or section tags inside `style.txt`.

---

## 8. CLI Reference (`yue-render`)

```text
usage: yue-render [-h] [-s STYLE_FILE] [-l LYRICS_FILE]
                  [--score-tokens SCORE_TOKENS] [--song-tokens SONG_TOKENS]
                  [--allow-context-extrapolation] [--cot {full,melody,off}]
                  [--seed SEED] [--ode-steps ODE_STEPS]
                  [--device {auto,mps,cuda,cpu}] [--model MODEL]
                  [--vae VAE] [-o OUTPUT]
                  [--strip-directions | --no-strip-directions]
                  [--clean-master] [--clean-start CLEAN_START]
                  [--clean-end CLEAN_END] [--request-out REQUEST_OUT]
```

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-s, --style-file` | Path to text file containing style/genre tags | `style.txt` |
| `-l, --lyrics-file` | Path to text file containing song lyrics (defaults to empty lyrics if omitted and no `lyrics.txt` exists) | `lyrics.txt` or `""` |
| `--score-tokens` | Stage 1 (ABC score planning) maximum token budget | `8000` |
| `--song-tokens` | Stage 2 (audio semantic generation) maximum token budget | `8800` |
| `--ode-steps` | Midpoint steps for ODE acoustic solver (use `16` for previews, `32` for full takes) | `32` |
| `--cot` | Score planning mode: `full`, `melody`, or `off` | `full` |
| `--device` | Compute device (`auto`, `mps`, `cuda`, `cpu`) | `auto` |
| `--clean-master` | Automatically post-process audio into master FLAC & 320k MP3 | `False` |
| `--clean-start` | Start offset in seconds for audio mastering | `0.0` |
| `--clean-end` | Optional end offset in seconds for audio mastering | `None` |
| `--allow-context-extrapolation` | Allow context to exceed 24,576 RoPE limit instead of clamping | `False` |
| `--strip-directions` | Automatically normalize verbose section tags and parentheticals | `True` |
| `--seed` | RNG seed for deterministic reproduction | `831001` |
| `-o, --output` | Base output directory (auto-increments as `output_takeN`) | `./output` |

---

## 9. References & Documentation

### Original Foundation Model & Research
* **YuE Foundation Model Repository**: [multimodal-art-projection/YuE](https://github.com/multimodal-art-projection/YuE)
* **YuE2-3B Checkpoint**: [m-a-p/YuE2-3B on Hugging Face](https://huggingface.co/m-a-p/YuE2-3B)
* **YuE2-VAE Checkpoint**: [m-a-p/YuE2-Vae on Hugging Face](https://huggingface.co/m-a-p/YuE2-Vae)
* **YuE Paper**: Yuan, R. et al., *YuE: Open-Source Foundation Model for Music Generation*, Multimodal Art Projection (M-A-P) & HKUST.
* **SheetSage Paper**: Chris Donahue et al., *SheetSage: Sequence-to-Sequence Symbolic Music Transcription*, arXiv.

### Flow Matching & Mathematical Foundations
* **Flow Matching for Generative Modeling**: Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nicklas, M., & Le, M. (2022). *Flow Matching for Generative Modeling*. arXiv:2210.02747.
* **Runge-Kutta Methods**: Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge-Kutta formulae*. Journal of Computational and Applied Mathematics.
* **ABC Notation Standard**: Walshaw, C. et al., *The ABC Music Standard 2.2*, [abcnotation.com](https://abcnotation.com/).

### Apple Silicon Metal & PyTorch MPS Documentation
* **PyTorch MPS Backend Guide**: [PyTorch Metal Performance Shaders (MPS) Documentation](https://pytorch.org/docs/stable/notes/mps.html)
* **PyTorch MPS Memory Management**: `PYTORCH_MPS_HIGH_WATERMARK_RATIO` documentation in [PyTorch Environment Variables](https://pytorch.org/docs/stable/notes/mps.html#environment-variables)
* **Apple Developer Metal Programming Guide**: [Metal Framework Documentation](https://developer.apple.com/documentation/metal)
* **Apple Silicon Unified Memory Architecture**: [Metal Best Practices Guide: Resource Management in Unified Memory](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/ResourceManagement.html)

---

## 10. License

This project is licensed under the [Apache License, Version 2.0](LICENSE).
The underlying YuE2 model weights and code are subject to the original licensing terms provided by Multimodal Art Projection (M-A-P) and HKUST.
