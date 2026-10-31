# YuE-Metal Example Song Prompts

This directory contains curated, production-tested musical style prompts and structured lyrics calibrated for YuE2 music generation.

---

## Example Tracks

### 1. `superuser_do/` (Full Single-Solve Album Epic, ~4:45–5:15)
* **Genre / Style:** Heavy Distorted Guitars, Screaming Lead Solo, Driving Hard Rock Riffs, Heavy Live Drums, 172 BPM.
* **Lyrics:** The complete Linux System Tuning anthem ("Superuser"). Full 6-line verses, pre-choruses, full choruses, an explicit `[guitar riff]`, a spoken sudo rule `[bridge]`, and a dedicated `[guitar solo]`.
* **Recommended Token Budget:** `--score-tokens 8000 --song-tokens 8800`
* **Run Command:**
  ```bash
  yue-render \
    -s examples/superuser_do/style.txt \
    -l examples/superuser_do/lyrics.txt \
    --score-tokens 8000 \
    --song-tokens 8800 \
    --clean-master
  ```

---

### 2. `radio_edit_rock/` (Concise Radio Edit, ~2:30–3:15)
* **Genre / Style:** Fast Alternative Rock, Electric Guitars, Bass, Driving Drums, 182 BPM. Clean melodic male vocals.
* **Lyrics:** Punchy 4-line verses and choruses with minimal turnaround overhead. Sized for fast generation and compact arrangement.
* **Recommended Token Budget:** `--score-tokens 6000 --song-tokens 5500`
* **Run Command:**
  ```bash
  yue-render \
    -s examples/radio_edit_rock/style.txt \
    -l examples/radio_edit_rock/lyrics.txt \
    --score-tokens 6000 \
    --song-tokens 5500 \
    --clean-master
  ```

---

### 3. `darksynth_rock/` (Cybernetic / Electronic Rock, ~3:30–4:00)
* **Genre / Style:** Electronic Rock, Darksynth Arpeggios, Heavy Distorted Guitars, Punchy Synth Bass, Industrial Live Drums, 174 BPM. Urgent melodic rock vocals.
* **Lyrics:** Cyberpunk/terminal execution theme with an explicit `[synth solo]`.
* **Recommended Token Budget:** `--score-tokens 7500 --song-tokens 7000`
* **Run Command:**
  ```bash
  yue-render \
    -s examples/darksynth_rock/style.txt \
    -l examples/darksynth_rock/lyrics.txt \
    --score-tokens 7500 \
    --song-tokens 7000 \
    --clean-master
  ```


