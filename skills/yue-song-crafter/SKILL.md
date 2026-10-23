---
name: yue-song-crafter
description: >-
  Guides Gemini agents in authoring production-grade style prompts and structured
  lyrics files tailored for the YuE2 music generation model. Provides genre templates,
  syllable meter guidelines, section sequencing, and rendering commands.
---

# YuE2 Song Crafter Skill

This skill enables Gemini agents to compose optimized style descriptions and structured lyric files for the **YuE2 (3B)** music generation pipeline.

---

## 1. Style Prompt Construction (`style.txt`)

YuE2 conditions its musical output through a single comma-separated paragraph. **The model weights the first 3 to 5 tags most heavily.**

### Syntax Structure:
```text
[Primary Genre & Lead Instrument], [Supporting Genres & Sub-genres], [Rhythm Section (Drums & Bass)], [Atmospheric & Production Accents], [Tempo in BPM], [Vocal Range, Style & Gender].
```

### Ready-to-Use Genre Templates

#### A. High-Gain Rock / Alternative Metal
```text
Heavy Distorted Electric Guitars, Screaming High-Gain Lead Guitar Solo, Driving Hard Rock Guitar Riffs, Alternative Metal, Post-Grunge, Heavy Live Rock Drums, Punchy Bass Guitar, 168 BPM. Gritty male rock vocals on verses, soaring emotional melodic vocals on chorus.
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

Tag | Purpose
:-- | :------
`[intro]` | Instrumental intro or spoken word prologue
`[verse]` | Story progression; rhythmic, lower-pitch vocal range
`[pre-chorus]` | Building tension and pitch leading to the hook
`[chorus]` | The main musical and lyrical climax; highest energy
`[guitar solo]` | Dedicated high-gain lead guitar solo
`[guitar riff]` | Short instrumental guitar hook between verses
`[synth solo]` | Electronic / synthesizer lead solo
`[bridge]` | Harmonic and thematic contrast before the final chorus
`[outro]` | Gradual resolution, instrumental fadeout, or spoken signoff

### Writing Guidelines for Lyrics:
1. **Syllable Cadence:** Maintain consistent meter (8–10 syllables per line for rock/pop; 12–16 for rap). Inconsistent line lengths cause YuE2 to rush or drag the phrasing.
2. **Rhyme Scheme:** Use strong AABB or ABAB schemes. Rhymes anchor the symbolic score planner's note duration predictions.
3. **No Non-Musical Inline Tags:** Do not write bracketed comments inside lines (e.g. `I walk away [drums stop]`). Put all arrangement cues into dedicated section headers.
4. **Complete Song Arc (6+ Minutes):**
   ```text
   [intro]
   [verse]
   [pre-chorus]
   [chorus]
   [guitar riff]
   [verse]
   [pre-chorus]
   [chorus]
   [bridge]
   [guitar solo]
   [chorus]
   [outro]
   ```

---

## 3. Render Execution

Once `style.txt` and `lyrics.txt` are written:

```bash
python3 render_yue.py \
  -s style.txt \
  -l lyrics.txt \
  --score-tokens 12288 \
  --song-tokens 30000 \
  -o output
```
*(The script will automatically clamp tokens to the native `24576` context window, configure Apple Silicon MPS or CUDA hardware, and output non-colliding folders `output_take1`, `output_take2`, etc.)*
