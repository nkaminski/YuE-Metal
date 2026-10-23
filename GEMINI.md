# Gemini Agent Guidelines: YuE2 Music Generation Pipeline

This workspace maintains a production-grade inference and rendering pipeline for the **YuE2 (3B)** music generation model on Apple Silicon (MPS), NVIDIA CUDA, and CPU.

When asked to generate songs, write lyrics, craft musical prompts, or invoke the renderer, follow these instructions.

---

## 1. File Responsibilities in this Workspace

* **`setup_yue.py`**: Environment bootstrap script (`git`, `git-lfs`, `ffmpeg`, virtualenv `.venv_yue`, editable `YuE` installation).
* **`render_yue.py`**: Production CLI driver that handles hardware routing (`device="auto"`), native context clamping (`<= 24576` tokens), and token limit overrides.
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
3. **Dual-Part Vocal Descriptions:** Specify both the verse delivery and chorus delivery (e.g., `Articulate rhythmic melodic-rap male verses; soaring, gritty, emotional rock vocals on pre-chorus and chorus`).
4. **No Markdown:** Do not use bullet points, bold tags, or quotation marks inside `style.txt`.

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
4. **Song Arc:** A full 5–7 minute generation typically requires:
   `[intro] -> [verse 1] -> [pre-chorus] -> [chorus] -> [guitar riff] -> [verse 2] -> [pre-chorus] -> [chorus] -> [bridge] -> [guitar solo] -> [chorus] -> [outro]`.

---

## 4. Execution Workflow

When tasked with generating a song:
1. Write the prompt to `style.txt` (or a descriptive name like `<track>_style.txt`).
2. Write the structured lyrics to `lyrics.txt` (or `<track>_lyrics.txt`).
3. Execute `render_yue.py`:
   ```bash
   python3 render_yue.py -s style.txt -l lyrics.txt --score-tokens 12288 --song-tokens 30000
   ```
4. Output directories auto-increment (`output_take1`, `output_take2`, ...) preventing folder collisions.
