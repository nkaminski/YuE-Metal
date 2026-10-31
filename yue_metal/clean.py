#!/usr/bin/env python3
"""
Audio mastering and post-processing utility for YuE2 music generations.
Handles intro/outro trimming, anti-pop micro-fades, and high-fidelity FLAC & MP3 exports.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_START = 17.2
DEFAULT_FADE_IN = 0.05
DEFAULT_FADE_OUT = 1.7


def parse_time(time_val: str | float | int | None) -> float | None:
    """
    Parse a time string (e.g. '17.2', '00:05:11.6', '5:11') or numeric value into seconds.
    """
    if time_val is None:
        return None
    if isinstance(time_val, (int, float)):
        return float(time_val)
    time_str = str(time_val).strip()
    if not time_str:
        return None
    if ":" in time_str:
        parts = time_str.split(":")
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
    return float(time_str)


def find_latest_audio(search_root: Path | str = ".") -> Path | None:
    """
    Locate the most recently rendered audio file (.flac or .wav) in search_root.
    Checks output_take* and output directories.
    """
    root = Path(search_root).resolve()
    candidate_dirs = sorted(
        [d for d in root.glob("output*") if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for d in candidate_dirs:
        for fname in ("audio.flac", "audio.wav"):
            fpath = d / fname
            if fpath.is_file():
                return fpath
    return None


def get_audio_info(file_path: Path | str) -> dict[str, Any]:
    """
    Query audio duration, sample rate, bit depth, and channels using ffprobe or afinfo.
    """
    path = Path(file_path)
    info: dict[str, Any] = {
        "duration": None,
        "sample_rate": None,
        "channels": None,
        "bits_per_sample": None,
    }
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=sample_rate,channels,bits_per_raw_sample",
            "-of",
            "default=noprint_wrappers=1:nokey=0",
            str(path),
        ]
        try:
            out = subprocess.check_output(cmd, text=True)
            for line in out.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k == "duration":
                        info["duration"] = float(v)
                    elif k == "sample_rate":
                        info["sample_rate"] = int(v)
                    elif k == "channels":
                        info["channels"] = int(v)
                    elif k == "bits_per_raw_sample":
                        info["bits_per_sample"] = int(v)
            return info
        except Exception:
            pass

    afinfo = shutil.which("afinfo")
    if afinfo:
        try:
            out = subprocess.check_output([afinfo, str(path)], text=True)
            dur_match = re.search(r"estimated duration:\s+([\d.]+)", out)
            if dur_match:
                info["duration"] = float(dur_match.group(1))
            sr_match = re.search(r"(\d+)\s+Hz", out)
            if sr_match:
                info["sample_rate"] = int(sr_match.group(1))
        except Exception:
            pass

    return info


def clean_audio(
    input_path: str | Path,
    start_time: float | str = 0.0,
    end_time: float | str | None = None,
    fade_in: float = DEFAULT_FADE_IN,
    fade_out: float = DEFAULT_FADE_OUT,
    output_flac: str | Path | None = None,
    export_mp3: bool = True,
) -> dict[str, Any]:
    """
    Master rendered audio: trim intro/outro, apply anti-pop micro-fades,
    and export high-resolution 24-bit 48kHz FLAC and 320kbps MP3.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for audio mastering but was not found on PATH.")

    inp = Path(input_path).resolve()
    if not inp.is_file():
        raise FileNotFoundError(f"Input audio file not found: {inp}")

    start_sec = parse_time(start_time) or 0.0
    end_sec = parse_time(end_time)

    if output_flac is not None:
        out_flac = Path(output_flac).resolve()
    else:
        out_flac = inp.parent / "audio_master_clean.flac"

    out_mp3 = out_flac.with_suffix(".mp3")
    out_flac.parent.mkdir(parents=True, exist_ok=True)

    # Build ffmpeg command line
    ffmpeg_args = ["-ss", str(start_sec)]
    if end_sec is not None:
        ffmpeg_args.extend(["-to", str(end_sec)])
    ffmpeg_args.extend(["-i", str(inp)])

    audio_filters = [f"afade=t=in:ss=0:d={fade_in}"]
    if end_sec is not None:
        seg_dur = max(0.0, end_sec - start_sec)
        fade_start = max(0.0, seg_dur - fade_out)
        audio_filters.append(f"afade=t=out:st={fade_start:.3f}:d={fade_out:.3f}")

    filter_str = ",".join(audio_filters)

    # 1. Export 24-bit FLAC
    cmd_flac = [
        ffmpeg,
        "-y",
        "-v",
        "warning",
        *ffmpeg_args,
        "-af",
        filter_str,
        "-c:a",
        "flac",
        str(out_flac),
    ]
    subprocess.check_call(cmd_flac)

    # 2. Export 320k MP3
    out_mp3_path = None
    if export_mp3:
        cmd_mp3 = [
            ffmpeg,
            "-y",
            "-v",
            "warning",
            "-i",
            str(out_flac),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(out_mp3),
        ]
        subprocess.check_call(cmd_mp3)
        out_mp3_path = out_mp3

    info = get_audio_info(out_flac)

    return {
        "flac": out_flac,
        "mp3": out_mp3_path,
        "duration": info["duration"],
        "sample_rate": info["sample_rate"],
        "channels": info["channels"],
        "bits_per_sample": info["bits_per_sample"],
    }


if __name__ == "__main__":
    from yue_metal.cli import clean_cli
    sys.exit(clean_cli())
