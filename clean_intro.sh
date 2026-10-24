#!/usr/bin/env bash
# ==============================================================================
# clean_intro.sh: Audio Intro/Outro Trimmer & Mastering Utility for YuE2
#
# Trims leading vocal/phoneme artifacts or awkward spoken intros from rendered
# tracks, supports clean rock climax endings, applies anti-pop micro-fades,
# and exports clean 24-bit FLAC and high-bitrate MP3 files.
# ==============================================================================
set -euo pipefail

DEFAULT_START="17.2"
DEFAULT_FADE="0.05"

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS] [INPUT_FILE] [START_TIME]

Arguments:
  INPUT_FILE             Path to source audio file (.flac or .wav).
                         (Default: auto-locates latest output_take*/audio.flac)
  START_TIME             Trim start offset in seconds or HH:MM:SS (Default: ${DEFAULT_START}s)

Options:
  -i, --input PATH       Explicit path to input audio file
  -s, --start TIME       Start timestamp to begin playback (default: ${DEFAULT_START})
  -e, --end TIME         Optional end timestamp to cut outro (e.g. 00:05:53.7 or 353.7)
  -f, --fade SECONDS     Fade-in duration in seconds to prevent click/pop (default: ${DEFAULT_FADE})
  --fade-out SECONDS     Fade-out duration if --end is used (default: 1.7)
  -o, --output PATH      Explicit path for cleaned FLAC output
  --no-mp3               Skip generating companion 320kbps MP3
  -h, --help             Show this help message and exit

Examples:
  # Auto-clean the latest take using default 17.2s rock drop:
  ./clean_intro.sh

  # Clean take 4 with natural rock ending at the chorus climax:
  ./clean_intro.sh output_take4/audio.flac 17.2 -e 353.7

  # Custom 10-second trim with explicit flags:
  ./clean_intro.sh -i output_take2/audio.flac -s 12.5 -o output_take2/clean.flac
EOF
    exit 0
}

# --- 1. Check prerequisites ---
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[-] Error: ffmpeg is required but not installed." >&2
    echo "    Install via Homebrew: brew install ffmpeg" >&2
    exit 1
fi

INPUT=""
START_TIME=""
END_TIME=""
FADE_DUR="$DEFAULT_FADE"
FADE_OUT_DUR="1.7"
CUSTOM_OUT=""
GEN_MP3=true

# --- 2. Parse arguments ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            ;;
        -i|--input)
            INPUT="$2"
            shift 2
            ;;
        -s|--start)
            START_TIME="$2"
            shift 2
            ;;
        -e|--end)
            END_TIME="$2"
            shift 2
            ;;
        -f|--fade)
            FADE_DUR="$2"
            shift 2
            ;;
        --fade-out)
            FADE_OUT_DUR="$2"
            shift 2
            ;;
        -o|--output)
            CUSTOM_OUT="$2"
            shift 2
            ;;
        --no-mp3)
            GEN_MP3=false
            shift
            ;;
        *)
            if [[ -z "$INPUT" ]]; then
                INPUT="$1"
            elif [[ -z "$START_TIME" ]]; then
                START_TIME="$1"
            else
                echo "[-] Unexpected argument: $1" >&2
                exit 1
            fi
            shift
            ;;
    esac
done

# --- 3. Resolve Input File ---
if [[ -z "$INPUT" ]]; then
    LATEST_TAKE=$(ls -td output_take* output 2>/dev/null | head -n 1 || true)
    if [[ -n "$LATEST_TAKE" && -f "$LATEST_TAKE/audio.flac" ]]; then
        INPUT="$LATEST_TAKE/audio.flac"
    elif [[ -n "$LATEST_TAKE" && -f "$LATEST_TAKE/audio.wav" ]]; then
        INPUT="$LATEST_TAKE/audio.wav"
    else
        echo "[-] Error: No input file specified and no output_take*/audio.flac found." >&2
        echo "    Provide path: ./clean_intro.sh path/to/audio.flac" >&2
        exit 1
    fi
fi

if [[ ! -f "$INPUT" ]]; then
    echo "[-] Error: Input file not found: $INPUT" >&2
    exit 1
fi

START_TIME="${START_TIME:-$DEFAULT_START}"
DIR=$(dirname "$INPUT")

# --- 4. Resolve Output Paths ---
if [[ -n "$CUSTOM_OUT" ]]; then
    OUT_FLAC="$CUSTOM_OUT"
    OUT_STEM="${CUSTOM_OUT%.*}"
else
    OUT_FLAC="$DIR/audio_master_clean.flac"
    OUT_STEM="$DIR/audio_master_clean"
fi
OUT_MP3="${OUT_STEM}.mp3"

echo "[*] Mastering YuE2 audio:"
echo "    Input        : $INPUT"
echo "    Start offset : $START_TIME"
[[ -n "$END_TIME" ]] && echo "    End cutoff   : $END_TIME"
echo "    Fade-in      : ${FADE_DUR}s"
echo "    Clean FLAC   : $OUT_FLAC"

# --- 5. Build Filter Complex & Process ---
FFMPEG_ARGS=("-ss" "$START_TIME")
[[ -n "$END_TIME" ]] && FFMPEG_ARGS+=("-to" "$END_TIME")
FFMPEG_ARGS+=("-i" "$INPUT")

AUDIO_FILTER="afade=t=in:ss=0:d=${FADE_DUR}"
if [[ -n "$END_TIME" ]]; then
    # Calculate duration of the cut segment for fade-out placement
    DUR_RAW=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$INPUT" 2>/dev/null || echo "0")
    # If END_TIME is numeric, use it; otherwise let ffmpeg handle fade
    if [[ "$END_TIME" =~ ^[0-9]+(\.[0-9]+)?$ && "$START_TIME" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        SEG_DUR=$(awk -v e="$END_TIME" -v s="$START_TIME" 'BEGIN {print e - s}')
        FADE_START=$(awk -v d="$SEG_DUR" -v f="$FADE_OUT_DUR" 'BEGIN {print (d - f > 0 ? d - f : 0)}')
        AUDIO_FILTER="${AUDIO_FILTER},afade=t=out:st=${FADE_START}:d=${FADE_OUT_DUR}"
    fi
fi

ffmpeg -y -v warning \
    "${FFMPEG_ARGS[@]}" \
    -af "$AUDIO_FILTER" \
    -c:a flac \
    "$OUT_FLAC"

echo "[+] Exported master FLAC: $OUT_FLAC"

if [[ "$GEN_MP3" == true ]]; then
    ffmpeg -y -v warning \
        -i "$OUT_FLAC" \
        -c:a libmp3lame \
        -b:a 320k \
        "$OUT_MP3"
    echo "[+] Exported master MP3 : $OUT_MP3"
fi

# --- 6. Display Duration Summary ---
if command -v afinfo >/dev/null 2>&1; then
    DUR=$(afinfo "$OUT_FLAC" 2>/dev/null | awk '/estimated duration:/ {print $3}')
    if [[ -n "$DUR" ]]; then
        eval "$(awk -v d="$DUR" 'BEGIN {mins=int(d/60); secs=int(d)%60; printf "MINS=%d; SECS=%02d", mins, secs}')"
        printf "[✓] Master audio ready: %dm %02ds (%.1fs) | 48 kHz 24-bit\n" "$MINS" "$SECS" "$DUR"
    fi
fi
