---
name: yue-song-crafter
description: >-
  Guides Gemini agents in authoring production-grade style prompts and structured
  lyrics files tailored for the YuE2 music generation model. Provides genre templates,
  duration estimation formulas, syllable meter guidelines, section sequencing, and rendering commands.
---

# YuE2 Song Crafter Skill

This skill enables Gemini agents to compose optimized style descriptions and structured lyric files for the **YuE2 (3B)** music generation pipeline, accurately target song durations, and prevent truncation.

---

## 1. Style Prompt Construction (`style.txt`)

YuE2 conditions its musical output through a single comma-separated paragraph. **The model weights the first 3 to 5 tags most heavily.**

### Syntax Structure:
```text
[Primary Genre & Lead Instrument], [Supporting Genres & Sub-genres], [Rhythm Section (Drums & Bass)], [Atmospheric & Production Accents], [Tempo in BPM], [Vocal Range, Style & Gender].
```

### Ready-to-Use Genre Templates

#### A. High-Gain Rock / Alternative Rock (The 11-Word Sweet Spot)
```text
Alternative Rock, Distorted Guitars, Heavy Live Drums, 175 BPM. Gritty male rock vocals.
```

#### B. Cinematic Big Beat / Electronic Rock (Pendulum / Prodigy Style)
```text
Heavy Overdriven Electric Guitars, Aggressive Big Beat, Electronic Rock, Pendulum Style, Melodic Bass, Darksynth Accents, Crisp Breakbeat Drums, Warm Reese Bass, 172 BPM. Articulate rhythmic melodic-rap male verses; soaring, gritty rock vocals on pre-chorus and chorus hooks.
```

#### C. Darksynth / Cyberpunk Electronic
```text
Darksynth, Cyberpunk Synthwave, Heavy Analog Synthesizers, Sweeping Arpeggios, Detuned Supersaw Leads, Distorted Industrial 808 Bass, Punchy Gated Drums, 140 BPM. Deep resonant baritone male vocals with subtle vocoder harmony on chorus.
```

#### D. Modern Melodic Hip-Hop / Trap
```text
Melodic Trap, Alternative Hip-Hop, Ambient Reversed Piano Melody, Deep 808 Sub-Bass, Crisp Rolling Hi-Hats, Half-Time Trap Drums, Warm Vinyl Saturation, 130 BPM. Rhythmic articulate male melodic rap verses, smooth auto-tuned melodic hook on chorus.
```

#### E. Cinematic Orchestral / Epic Trailer
```text
Cinematic Orchestral, Epic Trailer Music, Soaring French Horns, Driving Staccato Cello Ostinatos, Massive Taiko Drums, Huge Brass Braams, Lush Violin Melodies, 110 BPM. Powerful operatic female vocalise, dramatic choral harmonies.
```

---

## 2. Lyrics Architecture (`lyrics.txt`)

### Section Header Tags
YuE2 parses bracketed section tags to arrange the song structure. Always use explicit instrument tags for solo sections:

Tag | Purpose | Average Duration
:-- | :------ | :---------------
`[intro]` | Instrumental intro or spoken prologue | ~10–20 seconds
`[verse]` | Story progression; lower-pitch vocal range | ~15–25s (4 lines) / ~35–50s (8–10 lines)
`[pre-chorus]` | Building harmonic tension leading to the hook | ~10–15 seconds
`[chorus]` | Main melodic and lyrical climax; highest energy | ~15–25 seconds
`[guitar solo]` | Dedicated high-gain lead guitar solo | ~30–50 seconds
`[guitar riff]` | Short instrumental guitar hook between verses | ~10–15 seconds
`[synth solo]` | Dedicated synthesizer solo | ~30–50 seconds
`[bridge]` | Harmonic and thematic contrast before final chorus | ~20–35 seconds
`[outro]` | Gradual resolution, instrumental fade, or spoken signoff | ~10–25 seconds

### Writing Guidelines for Lyrics:
1. **Syllable Cadence:** Maintain consistent meter (8–10 syllables per line for rock/pop; 12–16 for rap). Inconsistent line lengths cause YuE2 to rush or drag phrasing.
2. **Rhyme Scheme:** Use strong AABB or ABAB schemes. Rhymes anchor the symbolic score planner's note duration predictions.
3. **No Non-Musical Inline Tags:** Do not write bracketed comments inside lines (e.g. `I walk away [drums stop]`). Put all arrangement cues into dedicated section headers.

---

## 3. Track Length Estimation & Anti-Truncation Rules

YuE2's acoustic token frame rate is exact:
$$\mathbf{25\text{ semantic tokens} = 1.0\text{ second of audio}}\quad (\mathbf{1{,}500\text{ tokens} = 1\text{ minute of audio}})$$

### The Anti-Truncation Law
* **Do NOT lower `--song-tokens` to make a song shorter.** The autoregressive model generates bars sequentially according to the symbolic score. If the lyrics require 6 minutes and you clamp at 3 minutes, the song will cut off mid-measure with `"truncated": true`.
* **To produce a shorter song naturally:** Shorten the section count and lines in `lyrics.txt`. Then set `--song-tokens` with a **1,000–1,500 token buffer** above the estimated token count to guarantee that the model hits `MUSIC_END` naturally.

> [!IMPORTANT]
> **Default Duration Policy (The 5:30 Rule):**
> Agents must **NEVER** recommend, default to, or author tracks over **5:30** (~8,000 semantic tokens) unless the user **expressly requests** an extended or progressive epic. Standard recommendations should target **2:30–4:00** (up to 5:00 max) to strictly uphold **The One Solve Rule** (synthesis entirely within Chunk 0, zero chunk seams, zero latent blending).

### Target Duration Formulas & Presets:

#### Preset 1: Concise / Radio Edit (~2:00 – 2:45 | ~3,000–4,000 tokens)
* **Structure:** `[intro] -> [verse] (4 lines) -> [chorus] (4 lines) -> [verse] (4 lines) -> [chorus] (4 lines) -> [outro] (2 lines)`
* **Solos:** None (only short vocal hooks).
* **CLI Budget:** `--score-tokens 6000 --song-tokens 5000`

#### Preset 2: Standard Album Track (~3:15 – 4:00 | ~4,800–6,000 tokens) — *Recommended Default*
* **Structure:** `[intro] -> [verse 1] (4–6 lines) -> [pre-chorus] (4 lines) -> [chorus] -> [verse 2] -> [pre-chorus] -> [chorus] -> [bridge] (4 lines) -> [chorus] -> [outro]`
* **Solos:** Optional short guitar/synth fill between verses.
* **CLI Budget:** `--score-tokens 8000 --song-tokens 7500`

#### Preset 3: Extended Progressive Epic (~5:30 – 7:00 | ~8,500–10,500 tokens) — *Opt-In Only (Explicit User Request Required)*
> [!WARNING]
> **Do NOT recommend or default to this preset.** Only use this structure if the user explicitly asks for an extended, long-form, or 5+ minute epic track. When explicitly requested, agents must mandate `--cot melody` to expand Chunk 0 capacity to 7:07, preventing multi-chunk phase pops without latent blending.
* **Structure:** Full 12-section arc: `[intro] -> [verse 1] (8–10 lines) -> [pre-chorus] -> [chorus] -> [guitar riff] -> [verse 2] (8–10 lines) -> [pre-chorus] -> [chorus] -> [bridge] (8–10 lines) -> [guitar solo] -> [chorus] -> [outro]`
* **CLI Budget:** `--score-tokens 12288 --song-tokens 30000 --cot melody` *(auto-clamped; melody mode preserves single ODE solve)*

### The One Solve Law (Preventing Acoustic Seams)
YuE2 computes acoustic ODE flow matching with a chunk capacity of:
$$\text{Max Single-Chunk Frames} = \frac{24{,}576 - \text{prefix\_tokens} - 3}{2}$$

If a track exceeds this limit, synthesis splits into multiple chunks with independent noise vectors, producing an audible chunk seam.
* **To ensure a single continuous ODE solve without seams:**
  * **Default Policy:** Always keep songs $\le 5\text{m } 30\text{s}$ so the entire render fits in Chunk 0 with standard settings.
  * **Extended Tracks (>5:30, only when expressly requested):** Pass `--cot melody` to reduce prefix overhead from ~6,800 to ~3,200 tokens, expanding single-chunk capacity to **7 minutes 7 seconds (10,686 frames)**.
  * **Post-Processing:** Use `./clean_intro.sh -s 17.2 -e <timestamp>` to trim leading spoken artifacts and conclude tracks on clean rock chord climaxes.

---

## 4. Render Execution

Once `style.txt` and `lyrics.txt` are written:

```bash
# Simply run with defaults (uses style.txt & lyrics.txt, 8000 score tokens, 8800 full ODE chunk tokens):
python3 render_yue.py

# Or pass custom paths / token budgets:
python3 render_yue.py \
  -s style.txt \
  -l lyrics.txt \
  --score-tokens 8000 \
  --song-tokens 8800 \
  -o output
```
*(The script automatically applies context window clamping, initializes Apple Silicon MPS / CUDA memory offloading, and auto-increments output directories).*
