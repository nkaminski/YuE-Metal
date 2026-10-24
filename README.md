# YuE2 Generalized Pipeline & Extended-Duration Renderer

A production-grade, hardware-resilient pipeline for bootstrapping and rendering extended music with the [YuE2](https://github.com/multimodal-art-projection/YuE) (3B) model on Apple Silicon (MPS), NVIDIA CUDA, and CPU.

---

## Key Features

- **Decoupled Architecture**:
  - `setup_yue.py`: Environment bootstrapper that validates prerequisites (`git`, `git-lfs`, `ffmpeg`), builds an isolated virtual environment (`.venv_yue`), clones `YuE`, and installs it in editable mode (`pip install -e .`).
  - `render_yue.py`: Production CLI inference driver accepting external style and lyrics text files.
- **Hardware Agnostic & Apple Silicon Resilient**:
  - Automatically selects `mps` on Apple Silicon, `cuda` on NVIDIA GPUs, or `cpu` as fallback.
  - **MPS Unified Memory Protection**: Solves Apple Silicon `MPSAllocator` high-watermark OOM crashes during ODE synthesis by setting `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`, enabling `offload_ar=True`, aliasing `torch.cuda.empty_cache = torch.mps.empty_cache`, and hooking cache flushes before/after ODE steps and VAE decode.
- **Stage Direction Cleaning & Solo Preservation**:
  - Automatically normalizes verbose section headers (e.g. `[Verse 1: Driving Rock]` $\rightarrow$ `[verse]`, `[Chorus - Full Band]` $\rightarrow$ `[chorus]`) and strips standalone parenthetical directions (`(Dramatic synth arpeggios...)`) so the model doesn't vocalize stage cues.
  - Preserves instrument-specific solo headers like `[guitar solo]`, `[synth solo]`, and `[guitar riff]`, allowing the symbolic score planner to arrange dedicated instrumental solos.
- **Deterministic Context & Token Limit Management**:
  - Overrides Stage 1 (ABC score planning) and Stage 2 (semantic audio generation) via YuE2's native protocol.
  - **Native Context Clamping (`--clamp-to-context`, default)**: Dynamically bounds `semantic.max_tokens` to `24576 - len(prefix)` (~12+ minutes of audio) to guarantee generations remain strictly inside the model's trained 24,576 RoPE context window without over-allocating KV cache memory.
  - **Opt-In Extrapolation (`--allow-context-extrapolation`)**: Allows generations to exceed 24,576 tokens via in-memory context expansion when requested.
- **Safe Directory Handling & Exit Code Management**:
  - Auto-increments output directories (`output_take1`, `output_take2`, ...) to prevent YuE2 crashes on existing folders.
  - Gracefully treats Exit Code 1 (token truncation) as success if the audio artifact (`.flac` or `.wav`) was synthesized.

---

## Quickstart

### 1. Bootstrap Workspace

```bash
python3 setup_yue.py
```

### 2. Render a Song

Create `style.txt` and `lyrics.txt`, then run:

```bash
python3 render_yue.py \
  -s style.txt \
  -l lyrics.txt \
  --score-tokens 12288 \
  --song-tokens 30000 \
  -o output
```

### 3. Clean & Master Intro (Post-Processing)

If a render has a muffled spoken intro, phoneme flutter, or delay before the first measure:

```bash
# Auto-detects latest take and trims to clean riff start (exports FLAC & 320k MP3):
./clean_intro.sh

# Or clean a specific take with custom timestamp:
./clean_intro.sh output_take4/audio.flac 17.2
```

---

## Track Length Estimation & Anti-Truncation Rules

YuE2 generates audio at an exact acoustic token rate:
$$\mathbf{25\text{ semantic tokens} = 1.0\text{ second of audio}}\quad (\mathbf{1{,}500\text{ tokens} = 1\text{ minute of audio}})$$

> [!CAUTION]
> **The Anti-Truncation Law:** Never attempt to shorten a song by simply reducing `--song-tokens`. The autoregressive model does not compress music to fit a smaller token budget; it will simply cut off mid-measure or mid-sentence with `"truncated": true`. To shorten a song without truncation, you **must prune the lyrics structure** and ensure `--song-tokens` has at least a **1,000–1,500 token buffer** above the estimated length so the model emits `MUSIC_END` naturally.

> [!IMPORTANT]
> **Default Duration Policy (The 5:30 Rule):**
> Agents and default presets strictly target **$\le$ 5:30** (typically 2:30–4:00). Never recommend or generate tracks exceeding 5:30 unless the user **expressly requests** an extended or progressive epic, upholding **The One Solve Rule** (Chunk 0 only, zero seams, zero latent blending).

### Duration & Structure Presets

Target Duration | Section Structure | Total Tokens | Recommended CLI Arguments
:--- | :--- | :--- | :---
**Concise / Radio Edit**<br>(~2:00 – 2:45) | `[intro]`<br>`[verse]` (4 lines)<br>`[chorus]` (4 lines)<br>`[verse]` (4 lines)<br>`[chorus]` (4 lines)<br>`[outro]` (2 lines) | ~3,000–4,000 | `--score-tokens 6000`<br>`--song-tokens 5000`
**Standard Album Track**<br>(~3:15 – 4:00)<br>*(Recommended Default)* | `[intro]`<br>`[verse]` (4–6 lines)<br>`[pre-chorus]` (4 lines)<br>`[chorus]` (4–6 lines)<br>`[verse]` (4–6 lines)<br>`[pre-chorus]`<br>`[chorus]`<br>`[bridge]` (4 lines)<br>`[chorus]`<br>`[outro]` | ~4,800–6,000 | `--score-tokens 8000`<br>`--song-tokens 7500`
**Extended / Progressive Epic**<br>(~5:30 – 7:00)<br>*(Opt-In Only: Explicit Request Required)* | `[intro]`<br>`[verse]` (8–10 lines)<br>`[pre-chorus]`<br>`[chorus]`<br>`[guitar riff]`<br>`[verse]` (8–10 lines)<br>`[pre-chorus]`<br>`[chorus]`<br>`[bridge]` (8–10 lines)<br>`[guitar solo]`<br>`[chorus]`<br>`[outro]` | ~8,500–10,500 | `--score-tokens 12288`<br>`--song-tokens 30000`<br>`--cot melody` *(One Solve)*

### The One Solve Law (Preventing Acoustic Seams)
YuE2 computes acoustic ODE flow matching with a chunk capacity of:
$$\text{Max Single-Chunk Frames} = \frac{24{,}576 - \text{prefix\_tokens} - 3}{2}$$

If a track exceeds this limit, synthesis splits into multiple chunks with independent noise vectors, producing an audible chunk seam.
* **To ensure a single continuous ODE solve without seams:**
  * **Default Policy:** Always keep songs $\le 5\text{m } 30\text{s}$; the entire render naturally fits in Chunk 0 with standard settings.
  * **For extended tracks (>5:30, only when expressly requested):** Pass `--cot melody` to reduce prefix overhead from ~6,800 to ~3,200 tokens, expanding single-chunk capacity to **7 minutes 7 seconds (10,686 frames)**.
  * Use `./clean_intro.sh -s 17.2 -e <timestamp>` to trim leading spoken artifacts and conclude tracks on clean rock chord climaxes.

---

## Style Prompt Architecture (`style.txt`)

YuE2 conditions its musical output through a single comma-separated paragraph. The model weights the **first 3 to 5 tags most heavily**.

```text
[Primary Genre & Dominant Subgenre], [Lead Instruments First], [Rhythm & Bass Foundation], [Production / Secondary Accents], [BPM], [Vocal Delivery & Gender Specifications].
```

**Example (Guitar-Forward High Energy):**
```text
Heavy Distorted Electric Guitars, Screaming High-Gain Lead Guitar Solo, Fast Driving Hard Rock Guitar Riffs, Up-Tempo Alternative Metal, High-Energy Electronic Rock, Pendulum Style, Industrial Metal, Rapid Live Rock Drums, Punchy Driving Bass Guitar, Darksynth Accents, 184 BPM. Rapid articulate rhythmic melodic-rap male verses, urgent soaring gritty rock vocals on chorus.
```

---

## Agent & LLM Skills

This repository includes guidelines and skills for LLM coding agents:
- **`GEMINI.md`**: Native workspace guidelines automatically loaded by Gemini agents.
- **`skills/yue-song-crafter/SKILL.md`**: Specialized skill with genre templates, meter guidelines, and section sequencing.

---

## CLI Arguments for `render_yue.py`

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-s, --style-file` | Path to style/genre tags file | `style.txt` |
| `-l, --lyrics-file` | Path to lyrics file | `lyrics.txt` |
| `--score-tokens` | Stage 1 (ABC score planning) token limit | `8000` |
| `--song-tokens` | Stage 2 (audio generation) token limit (full ODE chunk) | `8800` |
| `--allow-context-extrapolation` | Allow context to exceed 24,576 instead of clamping | `False` |
| `--cot` | Chain-of-thought score planning mode (`full`, `melody`, `off`) | `full` |
| `-o, --output` | Base output directory (auto-increments `output_takeN`) | `./output` |
| `--strip-directions` | Normalize bracketed headers & strip parentheticals | `True` |
| `--device` | Compute device (`auto`, `mps`, `cuda`, `cpu`) | `auto` |
| `--model` | Hugging Face model repository or local directory | `m-a-p/YuE2-3B` |
| `--vae` | Hugging Face VAE repository or local directory | `m-a-p/YuE2-Vae` |
| `--seed` | RNG seed for reproducible generation | `831001` |
