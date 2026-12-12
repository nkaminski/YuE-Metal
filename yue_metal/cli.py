#!/usr/bin/env python3
"""
Command-line interfaces for YuE-Metal tools.
Exposes `render_cli()`, `clean_cli()`, and `setup_cli()`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from yue_metal.clean import (
    DEFAULT_FADE_IN,
    DEFAULT_FADE_OUT,
    DEFAULT_START,
    clean_audio,
    find_latest_audio,
    get_audio_info,
)
from yue_metal.render import (
    SCRIPT_DIR,
    render_song,
)
from yue_metal.bootstrap import (
    DEFAULT_REPO_DIR,
    DEFAULT_VENV_DIR,
    bootstrap_workspace,
)


def render_cli(args: Sequence[str] | None = None) -> int:
    """CLI entrypoint for rendering YuE2 songs."""
    parser = argparse.ArgumentParser(
        prog="yue-render",
        description="Render extended YuE2 music tracks from style and lyrics files on Apple Silicon (MPS), CUDA, and CPU.",
    )
    default_style = (
        Path("style.txt")
        if Path("style.txt").is_file()
        else (
            Path("examples/superuser_do/style.txt")
            if Path("examples/superuser_do/style.txt").is_file()
            else None
        )
    )

    parser.add_argument(
        "-s",
        "--style-file",
        type=Path,
        default=None,
        help="Path to the text file containing style/genre tags (default: style.txt).",
    )
    parser.add_argument(
        "-l",
        "--lyrics-file",
        type=Path,
        default=None,
        help="Path to the text file containing song lyrics (default: lyrics.txt if present, otherwise empty lyrics).",
    )
    parser.add_argument(
        "--score-tokens",
        type=int,
        default=8000,
        help="Stage-1 (ABC score planning) maximum token budget (default: 8000 for full single-chunk score).",
    )
    parser.add_argument(
        "--song-tokens",
        type=int,
        default=8800,
        help="Stage-2 (audio semantic generation) maximum token budget (default: 8800; full single ODE chunk capacity ~5m 52s).",
    )
    parser.add_argument(
        "--allow-context-extrapolation",
        action="store_true",
        default=False,
        help="Allow prefix + max_tokens to exceed the checkpoint's native 24576 RoPE window instead of clamping.",
    )
    parser.add_argument(
        "--cot",
        choices=("full", "melody", "off"),
        default="full",
        help="Chain-of-thought score planning mode (default: full).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic integer RNG seed (default: YuE2's 831001).",
    )
    parser.add_argument(
        "--ode-steps",
        type=int,
        default=32,
        help="Number of ODE solver midpoint steps for audio synthesis (default: 32; lower e.g. 16 for fast preview snippets).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="Execution device passed to YuE2Pipeline (default: auto).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="m-a-p/YuE2-3B",
        help="Model repository or local path (default: m-a-p/YuE2-3B).",
    )
    parser.add_argument(
        "--vae",
        type=str,
        default="m-a-p/YuE2-Vae",
        help="VAE repository or local path (default: m-a-p/YuE2-Vae).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=SCRIPT_DIR / "output",
        help="Base output directory name; auto-increments as output_take1, output_take2, etc.",
    )
    parser.add_argument(
        "--strip-directions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize verbose stage directions like '[Verse 1: Driving Rock]' to '[verse]' (default: True).",
    )
    parser.add_argument(
        "--clean-master",
        action="store_true",
        default=False,
        help="Automatically apply anti-pop micro-fade and export cleaned 24-bit FLAC & 320k MP3 master.",
    )
    parser.add_argument(
        "--clean-start",
        type=float,
        default=0.0,
        help="Start offset in seconds for audio mastering (default: 0.0s).",
    )
    parser.add_argument(
        "--clean-end",
        type=float,
        default=None,
        help="Optional end offset in seconds for audio mastering.",
    )
    parser.add_argument(
        "--request-out",
        type=Path,
        default=None,
        help="Optional path to write the generated request.json payload (default: <output_dir>/request.json).",
    )

    parsed = parser.parse_args(args)

    style_file = parsed.style_file if parsed.style_file is not None else default_style
    if style_file is None or not style_file.is_file():
        parser.error(
            "Style file not specified and default 'style.txt' not found. "
            "Please provide -s/--style-file."
        )

    if parsed.lyrics_file is not None:
        if not parsed.lyrics_file.is_file():
            parser.error(f"Lyrics file not found: {parsed.lyrics_file}")
        lyrics_input: Path | str = parsed.lyrics_file
    elif Path("lyrics.txt").is_file():
        lyrics_input = Path("lyrics.txt")
    elif parsed.style_file is None and Path("examples/superuser_do/lyrics.txt").is_file():
        lyrics_input = Path("examples/superuser_do/lyrics.txt")
    else:
        lyrics_input = ""

    res = render_song(
        style=style_file,
        lyrics=lyrics_input,
        output_dir=parsed.output,
        score_tokens=parsed.score_tokens,
        song_tokens=parsed.song_tokens,
        cot=parsed.cot,
        ode_steps=parsed.ode_steps,
        seed=parsed.seed,
        allow_context_extrapolation=parsed.allow_context_extrapolation,
        strip_directions=parsed.strip_directions,
        device=parsed.device,
        model=parsed.model,
        vae=parsed.vae,
        request_out=parsed.request_out,
        clean_master=parsed.clean_master,
        clean_start=parsed.clean_start,
        clean_end=parsed.clean_end,
    )

    if res["status"] == "failed":
        print(f"\n[!] YuE2 render failed with exit code {res['returncode']}.", file=sys.stderr)
        return res["returncode"]
    return 0


def clean_cli(args: Sequence[str] | None = None) -> int:
    """CLI entrypoint for cleaning and mastering audio."""
    parser = argparse.ArgumentParser(
        prog="yue-clean",
        description="Master YuE2 audio: trim intro/outro, apply anti-pop micro-fades, and export 24-bit FLAC & 320k MP3.",
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        default=None,
        type=Path,
        help="Path to source audio file (.flac or .wav). Defaults to latest take in output*/audio.flac.",
    )
    parser.add_argument(
        "start_positional",
        nargs="?",
        default=None,
        help="Trim start offset in seconds or HH:MM:SS (Default: 17.2s).",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help="Explicit path to input audio file.",
    )
    parser.add_argument(
        "-s",
        "--start",
        default=None,
        help=f"Start timestamp to begin playback (default: {DEFAULT_START}s).",
    )
    parser.add_argument(
        "-e",
        "--end",
        default=None,
        help="Optional end timestamp to cut outro (e.g. 00:05:11.6 or 311.6).",
    )
    parser.add_argument(
        "-f",
        "--fade",
        type=float,
        default=DEFAULT_FADE_IN,
        help=f"Fade-in duration in seconds (default: {DEFAULT_FADE_IN}s).",
    )
    parser.add_argument(
        "--fade-out",
        type=float,
        default=DEFAULT_FADE_OUT,
        help=f"Fade-out duration in seconds if --end is used (default: {DEFAULT_FADE_OUT}s).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Explicit path for cleaned FLAC output (default: <input_dir>/audio_master_clean.flac).",
    )
    parser.add_argument(
        "--no-mp3",
        action="store_true",
        default=False,
        help="Skip generating companion 320kbps MP3.",
    )

    parsed = parser.parse_args(args)

    # 1. Resolve input file
    input_file = parsed.input or parsed.input_file
    if input_file is None:
        input_file = find_latest_audio(".")
        if input_file is None:
            parser.error("No input file specified and no output*/audio.flac found. Please provide an input file.")

    if not input_file.is_file():
        parser.error(f"Input file not found: {input_file}")

    # 2. Resolve start time
    start_time = parsed.start or parsed.start_positional or DEFAULT_START

    print("[*] Mastering YuE2 audio:")
    print(f"    Input        : {input_file}")
    print(f"    Start offset : {start_time}")
    if parsed.end:
        print(f"    End cutoff   : {parsed.end}")
    print(f"    Fade-in      : {parsed.fade}s")

    try:
        res = clean_audio(
            input_path=input_file,
            start_time=start_time,
            end_time=parsed.end,
            fade_in=parsed.fade,
            fade_out=parsed.fade_out,
            output_flac=parsed.output,
            export_mp3=not parsed.no_mp3,
        )
    except Exception as exc:
        sys.exit(f"[-] Error during mastering: {exc}")

    print(f"[+] Exported master FLAC: {res['flac']}")
    if res.get("mp3"):
        print(f"[+] Exported master MP3 : {res['mp3']}")

    dur = res.get("duration")
    if dur:
        mins = int(dur // 60)
        secs = int(dur % 60)
        sr = res.get("sample_rate") or 48000
        bits = res.get("bits_per_sample") or 24
        print(f"[✓] Master audio ready: {mins}m {secs:02d}s ({dur:.1f}s) | {sr // 1000} kHz {bits}-bit")

    return 0


def setup_cli(args: Sequence[str] | None = None) -> int:
    """CLI entrypoint for environment bootstrapping."""
    parser = argparse.ArgumentParser(
        prog="yue-setup",
        description="Bootstrap the isolated Python environment and clone/install YuE2.",
    )
    parser.add_argument(
        "--venv-dir",
        type=Path,
        default=DEFAULT_VENV_DIR,
        help=f"Path to the virtual environment directory (default: {DEFAULT_VENV_DIR}).",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=DEFAULT_REPO_DIR,
        help=f"Path to the YuE repository directory (default: {DEFAULT_REPO_DIR}).",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=None,
        help="Path or name of a Python 3.10-3.14 interpreter to use for the virtualenv (default: auto-detect, preferring the latest supported version).",
    )

    parsed = parser.parse_args(args)
    try:
        bootstrap_workspace(
            venv_dir=parsed.venv_dir,
            repo_dir=parsed.repo_dir,
            python_executable=parsed.python,
        )
        return 0
    except Exception as exc:
        print(f"[!] Setup failed: {exc}", file=sys.stderr)
        return 1
