# YuE2 Generalized Pipeline & Extended-Duration Renderer

A clean, production-grade two-script pipeline for bootstrapping and rendering music with the [YuE2](https://github.com/multimodal-art-projection/YuE) model on Apple Silicon (MPS), NVIDIA CUDA, or CPU.

## Key Features

- **Decoupled Architecture**:
  - `setup_yue.py`: Environment bootstrapper that validates prerequisites (`git`, `git-lfs`, `ffmpeg`), builds an isolated virtual environment (`.venv_yue`), clones `YuE`, and installs it in editable mode (`pip install -e .`).
  - `render_yue.py`: CLI inference driver accepting external style and lyrics text files.
- **Hardware Agnostic**:
  - Automatically selects `mps` on Apple Silicon, `cuda` on NVIDIA GPUs, or `cpu` as fallback without brittle CUDA mocking.
- **Stage Direction Cleaning**:
  - Automatically normalizes verbose section headers (e.g. `[Verse 1: Driving Rock]` $\rightarrow$ `[verse]`, `[Chorus - Full Band]` $\rightarrow$ `[chorus]`) and strips standalone parenthetical directions (`(Dramatic synth arpeggios...)`) so the model doesn't vocalize stage cues.
- **Deterministic Context & Token Limit Management**:
  - Overrides Stage 1 (ABC score planning, default 12,288 tokens) and Stage 2 (semantic audio generation, default 30,000 tokens) via YuE2's native protocol.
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

### CLI Arguments for `render_yue.py`

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-s, --style-file` | Path to style/genre tags file *(required)* | - |
| `-l, --lyrics-file` | Path to lyrics file *(required)* | - |
| `--score-tokens` | Stage 1 (ABC score planning) token limit | `12288` |
| `--song-tokens` | Stage 2 (audio generation) token limit | `30000` |
| `--allow-context-extrapolation` | Allow context to exceed 24,576 instead of clamping | `False` |
| `--cot` | Chain-of-thought score planning mode (`full`, `melody`, `off`) | `full` |
| `-o, --output` | Base output directory (auto-increments `output_takeN`) | `./output` |
| `--strip-directions` | Normalize bracketed headers & strip parentheticals | `True` |
| `--device` | Compute device (`auto`, `mps`, `cuda`, `cpu`) | `auto` |
| `--model` | Hugging Face model repository or local directory | `m-a-p/YuE2-3B` |
| `--vae` | Hugging Face VAE repository or local directory | `m-a-p/YuE2-Vae` |
| `--seed` | RNG seed for reproducible generation | `831001` |
