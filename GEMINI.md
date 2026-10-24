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
> Agents must **NEVER** recommend, default to, or author tracks over **5:30** (~8,000 semantic tokens) unless the user **expressly requests** an extended or progressive epic. Standard recommendations should target **2:30–4:30** (up to 5:00 max) to strictly uphold **The One Solve Rule** (synthesis entirely within Chunk 0, zero chunk seams, zero latent blending).

### Empirical Component Estimation Heuristics (Calibrated to Real Generative Behavior):
YuE2 does not recite lyrics like speech; it sustains syllables, holds vowels, and inserts instrumental measure turnarounds:
* **Per Sung Line (Rock/Pop at 160–180 BPM):** $\mathbf{\approx 125\text{–}150\text{ tokens}}$ ($\approx 5.0\text{–}6.0\text{s}$ per line including rhythm pickups).
* **Short 4-line Section (Pre-Chorus / Short Verse):** $\mathbf{\approx 500\text{–}650\text{ tokens}}$ ($\approx 20\text{–}26\text{s}$).
* **Medium 6-line Section (Standard Verse):** $\mathbf{\approx 750\text{–}900\text{ tokens}}$ ($\approx 30\text{–}36\text{s}$).
* **Full 8-line Section (Full Chorus / Extended Verse):** $\mathbf{\approx 1{,}000\text{–}1{,}250\text{ tokens}}$ ($\approx 40\text{–}50\text{s}$).
* **Dedicated Solo (`[guitar solo]`, `[synth solo]`):** $\mathbf{\approx 850\text{–}1{,}250\text{ tokens}}$ ($\approx 35\text{–}50\text{s}$, 16–24 bars).
* **Instrumental Riff / Transition (`[guitar riff]`):** $\mathbf{\approx 300\text{–}500\text{ tokens}}$ ($\approx 12\text{–}20\text{s}$, 8–12 bars).
* **Automatic Head & Tail (Crucial Factor):** Even when `[intro]` and `[outro]` tags are omitted, YuE2 *always* plans an initial pickup ($\approx 10\text{–}15\text{s}$) and final chord decay ($\approx 15\text{–}25\text{s}$), adding $\mathbf{\approx 600\text{–}900\text{ tokens}}$ ($\approx 25\text{–}35\text{s}$) of unavoidable instrumental audio!

### Duration & Structure Presets:

Target Duration | Section Structure | Total Tokens | CLI Arguments
:--- | :--- | :--- | :---
**Concise / Radio Edit**<br>(~2:30 – 3:15) | ~18–22 vocal lines max<br>`[verse]` (4–6) $\rightarrow$ `[chorus]` (4) $\rightarrow$ `[verse]` (4–6) $\rightarrow$ `[chorus]` (4) | ~3,750–4,800 | `--score-tokens 6000`<br>`--song-tokens 5500`
**Standard Album Track**<br>(~3:45 – 4:30)<br>*(Recommended Default)* | ~28–34 vocal lines total<br>Two 6-line verses, two pre-choruses, 3 choruses, 1 solo OR bridge | ~5,600–6,800 | `--score-tokens 8000`<br>`--song-tokens 7500`
**Full Rock / Single-Solve Max**<br>(~4:45 – 5:15) | ~40–45 vocal lines total<br>Two verses, two pre-choruses, 3 choruses, bridge (5 lines), guitar solo, guitar riff | ~7,100–7,900 | `--score-tokens 8000`<br>`--song-tokens 8800`
**Extended / Progressive Epic**<br>(~5:30 – 7:00)<br>*(Opt-In Only: Explicit Request Required)* | Full 12-section arc (55+ lines + extended bridge + extended solo) | ~8,500–10,500 | `--score-tokens 12288`<br>`--song-tokens 30000`<br>`--cot melody` *(One Solve)*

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
