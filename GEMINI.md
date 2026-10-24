# Gemini Agent Guidelines: YuE2 Music Generation Pipeline

This workspace maintains a production-grade inference and rendering pipeline for the **YuE2 (3B)** music generation model on Apple Silicon (MPS), NVIDIA CUDA, and CPU.

When asked to generate songs, write lyrics, craft musical prompts, or invoke the renderer, follow these instructions.

---

## 1. File Responsibilities in this Workspace

* **`setup_yue.py`**: Environment bootstrap script (`git`, `git-lfs`, `ffmpeg`, virtualenv `.venv_yue`, editable `YuE` installation).
* **`render_yue.py`**: Production CLI driver that handles hardware routing (`device="auto"`), native context clamping (`<= 24576` tokens), and token limit overrides.
* **`clean_intro.sh`**: Audio post-processing script that trims leading spoken/phoneme artifacts, applies an anti-pop micro-fade, and exports radio-ready 24-bit FLAC & 320k MP3.
* **`style.txt`**: External plain text file containing genre tags, instrumentation, BPM, and vocal delivery specifications.
* **`lyrics.txt`**: External plain text file containing structured lyrics and section headers.

---

## 2. Style Prompt Architecture (`style.txt`)

YuE2's symbolic score planner and semantic acoustic generator are conditioning-sensitive. Always format `style.txt` as a single, coherent comma-delimited paragraph following this priority sequence:

```text
[Primary Genre & Dominant Subgenre], [Lead Instruments First], [Rhythm & Bass Foundation], [Production / Secondary Accents], [BPM], [Vocal Delivery & Gender Specifications].
```

### Golden Rules for Style Prompts:
1. **Front-Load Dominant Lead Instruments:** YuE2 weights the first 3–5 tokens most heavily. If the user wants heavy guitars, write `Heavy Distorted Electric Guitars, Lead Guitar Riffs, Hard Rock...` at the very beginning. If electronic, write `Darksynth, Synthwave, Vintage Analog Synths...` first.
2. **Explicit BPM:** Always provide an explicit tempo (e.g., `172 BPM`, `128 BPM`, `90 BPM`).
3. **Dual-Part Vocal Descriptions:** Specify delivery cleanly without genre-mixing words that trigger unwanted styles (e.g., avoid `melodic-rap` if you want pure rock).
4. **Keep it Concise (10–15 Words Sweet Spot):** Avoid overloading with competing subgenres (e.g. mixing `Darksynth`, `Electronic Rock`, and `Pendulum Style` with rock guitars). Overly long prompts dilute attention and trigger synthetic cadences.
5. **No Markdown:** Do not use bullet points, bold tags, or quotation marks inside `style.txt`.

---

## 3. Lyrics Architecture (`lyrics.txt`)

YuE2 assigns notes to syllables during Stage 1 (ABC score planning). Structure `lyrics.txt` using bracketed section tags:

### Supported Section Tags:
* `[intro]`
* `[verse]`
* `[pre-chorus]`
* `[chorus]`
* `[bridge]`
* `[guitar solo]` / `[synth solo]` / `[piano solo]` *(explicit instrument tags)*
* `[guitar riff]` / `[instrumental]`
* `[outro]`

### Golden Rules for Lyrics:
1. **Instrument-Specific Solos:** Use `[guitar solo]` or `[synth solo]` instead of generic `[solo]`. The parser preserves instrument names for the symbolic planner.
2. **Consistent Meter & Syllable Cadence:** Maintain consistent syllable counts (e.g., 8–10 syllables per line for rock/pop verses) to prevent rushed or slurred phrasing.
3. **No Non-Vocal Stage Directions:** Avoid inline bracketed directions like `[Heavy drum fill here]` inside verse blocks; place all musical shifts into distinct section headers.

---

## 4. Track Length Estimation & Anti-Truncation Rules

YuE2 generates audio at an exact acoustic token rate:
$$\mathbf{25\text{ semantic tokens} = 1.0\text{ second of audio}}\quad (\mathbf{1{,}500\text{ tokens} = 1\text{ minute}})$$

> [!CAUTION]
> **The Anti-Truncation Law:** Never attempt to shorten a song by simply reducing `--song-tokens`. The autoregressive model does not compress music to fit a smaller token budget; it will simply cut off mid-measure or mid-sentence with `"truncated": true`. To shorten a song without truncation, you **must prune the lyrics structure** and ensure `--song-tokens` has at least a **1,000–1,500 token buffer** above the estimated length so the model emits `MUSIC_END` naturally.

> [!IMPORTANT]
> **Default Duration Policy (The 5:30 Rule):**
> Agents must **NEVER** recommend, default to, or author tracks over **5:30** (~8,000 semantic tokens) unless the user **expressly requests** an extended or progressive epic. Standard recommendations should target **2:30–4:00** (up to 5:00 max) to strictly uphold **The One Solve Rule** (synthesis entirely within Chunk 0, zero chunk seams, zero latent blending).

### Component Duration Heuristics:
* **Standard 4-line verse / chorus:** ~15–22 seconds (~375–550 tokens)
* **Extended 8–10 line verse:** ~35–50 seconds (~875–1,250 tokens)
* **Explicit solo (`[guitar solo]`, `[synth solo]`):** ~30–50 seconds (~750–1,250 tokens)
* **Instrumental riff / fill (`[guitar riff]`):** ~10–15 seconds (~250–375 tokens)
* **Intro / Outro:** ~10–25 seconds (~250–600 tokens) each
* **Tempo Factor:** Higher BPM (170–190 BPM) compresses measures into fewer physical seconds; lower BPM (70–100 BPM) expands duration.

### Duration & Structure Presets:

Target Duration | Section Structure | Total Tokens | CLI Arguments
:--- | :--- | :--- | :---
**Concise / Radio Edit**<br>(~2:00 – 2:45) | `[intro]`<br>`[verse]` (4 lines)<br>`[chorus]` (4 lines)<br>`[verse]` (4 lines)<br>`[chorus]` (4 lines)<br>`[outro]` (2 lines) | ~3,000–4,000 | `--score-tokens 6000`<br>`--song-tokens 5000`
**Standard Album Track**<br>(~3:15 – 4:00)<br>*(Recommended Default)* | `[intro]`<br>`[verse]` (4–6 lines)<br>`[pre-chorus]` (4 lines)<br>`[chorus]` (4–6 lines)<br>`[verse]` (4–6 lines)<br>`[pre-chorus]`<br>`[chorus]`<br>`[bridge]` (4 lines)<br>`[chorus]`<br>`[outro]` | ~4,800–6,000 | `--score-tokens 8000`<br>`--song-tokens 7500`
**Extended / Progressive Epic**<br>(~5:30 – 7:00)<br>*(Opt-In Only: Explicit Request Required)* | `[intro]`<br>`[verse]` (8–10 lines)<br>`[pre-chorus]`<br>`[chorus]`<br>`[guitar riff]`<br>`[verse]` (8–10 lines)<br>`[pre-chorus]`<br>`[chorus]`<br>`[bridge]` (8–10 lines)<br>`[guitar solo]`<br>`[chorus]`<br>`[outro]` | ~8,500–10,500 | `--score-tokens 12288`<br>`--song-tokens 30000`<br>`--cot melody` *(One Solve)*

### The One Solve Law (Preventing Acoustic Chunk Seams):
YuE2's acoustic flow matching generates audio in discrete ODE chunks:
$$\text{Max Single-Chunk Frames} = \frac{24{,}576 - \text{prefix\_tokens} - 3}{2}$$

> [!IMPORTANT]
> **The One Solve Law:** When a song's duration exceeds the single-chunk frame limit, YuE2 splits acoustic synthesis into multiple chunks (Chunk 0, Chunk 1, etc.) solved with independent noise tensors and concatenated without crossfade, creating an audible phase pop or acoustic discontinuity at the seam (as heard around 5:37 in unoptimized tracks).
> * **To guarantee seamless, continuous audio (The One Solve Rule):**
>   1. **Default Policy:** Always keep songs $\le 5\text{m } 30\text{s}$; the entire song naturally fits in Chunk 0 with zero seams.
>   2. **For extended 6+ to 7+ minute epics (only when expressly requested):** Set `--cot melody` (instead of `--cot full`). Melody-only score planning reduces prefix tokens from ~6,800 to ~3,200, which **expands the single ODE solve capacity from 5m 54s to 7 minutes 7 seconds (10,686 frames)**, rendering the entire epic in a single continuous ODE solve with zero chunk seams!
>   3. **Post-Processing:** Use `./clean_intro.sh -s 17.2 -e <timestamp>` to trim leading spoken artifacts and conclude songs on clean rock chord climaxes.

---

## 5. Execution Workflow

When tasked with generating a song:
1. Estimate target duration (default to $\le$ 5:30; do not recommend >5:30 unless expressly requested) and choose the appropriate section structure and verse line count.
2. Write the prompt to `style.txt` (or `<track>_style.txt`).
3. Write the structured lyrics to `lyrics.txt` (or `<track>_lyrics.txt`).
4. Execute `render_yue.py` (defaults to `--score-tokens 8000` and `--song-tokens 8800`, sized for a full ODE chunk):
   ```bash
   python3 render_yue.py
   # Or with explicit overrides:
   python3 render_yue.py -s style.txt -l lyrics.txt --score-tokens 8000 --song-tokens 8800
   ```
5. Output directories auto-increment (`output_take1`, `output_take2`, ...) preventing folder collisions.
