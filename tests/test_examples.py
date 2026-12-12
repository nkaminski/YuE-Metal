#!/usr/bin/env python3
"""
Unit and integration tests for YuE-Metal example prompts and runtime pipeline.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yue_metal
from yue_metal import (
    build_request_payload,
    clean_audio,
    find_latest_audio,
    get_audio_info,
    resolve_output_directory,
    strip_stage_directions,
)
from yue_metal.cli import clean_cli, render_cli, setup_cli

VALID_TAGS = {
    "[verse]",
    "[chorus]",
    "[pre-chorus]",
    "[bridge]",
    "[intro]",
    "[outro]",
    "[guitar solo]",
    "[synth solo]",
    "[piano solo]",
    "[solo]",
    "[guitar riff]",
    "[instrumental]",
}


def test_example_files_exist_and_validate():
    """Verify all example pairs exist, have valid formatting, and parse into payloads."""
    examples_dir = PROJECT_ROOT / "examples"
    example_sets = [
        ("examples/superuser_do/style.txt", "examples/superuser_do/lyrics.txt"),
        ("examples/radio_edit_rock/style.txt", "examples/radio_edit_rock/lyrics.txt"),
        ("examples/darksynth_rock/style.txt", "examples/darksynth_rock/lyrics.txt"),
        ("style.txt", "lyrics.txt"),
    ]

    for style_rel, lyrics_rel in example_sets:
        style_path = PROJECT_ROOT / style_rel
        lyrics_path = PROJECT_ROOT / lyrics_rel

        assert style_path.is_file(), f"Missing style file: {style_path}"
        assert lyrics_path.is_file(), f"Missing lyrics file: {lyrics_path}"

        style_text = style_path.read_text(encoding="utf-8").strip()
        lyrics_text = lyrics_path.read_text(encoding="utf-8").strip()

        # 1. Style prompt validation
        assert len(style_text) > 10, f"Style text too short in {style_rel}"
        assert re.search(r"\b\d{2,3}\s*BPM\b", style_text, re.IGNORECASE), (
            f"Missing explicit BPM in {style_rel}: {style_text}"
        )
        assert "[" not in style_text and "]" not in style_text, (
            f"Style text should not contain bracketed tags in {style_rel}"
        )

        # 2. Lyrics validation
        assert len(lyrics_text) > 20, f"Lyrics text too short in {lyrics_rel}"
        tags_found = re.findall(r"\[[^\]\n]+\]", lyrics_text)
        assert len(tags_found) >= 2, f"Expected multiple section tags in {lyrics_rel}"

        # Clean tags and check they map to valid YuE tags
        cleaned_lyrics = strip_stage_directions(lyrics_text)
        cleaned_tags = re.findall(r"\[[^\]\n]+\]", cleaned_lyrics)
        for tag in cleaned_tags:
            assert tag in VALID_TAGS, f"Unrecognized section tag '{tag}' in {lyrics_rel}"

        # 3. Payload builder validation
        payload = build_request_payload(
            style_file=style_path,
            lyrics_file=lyrics_path,
            score_tokens=4000,
            song_tokens=4000,
            cot="full",
        )
        assert "style" in payload and len(payload["style"]) > 0
        assert "lyrics" in payload and len(payload["lyrics"]) > 0
        assert payload["abc_sampling"]["max_tokens"] == 4000
        assert payload["semantic_sampling"]["max_tokens"] == 4000
        print(f"[✓] Validated example set: {style_rel} & {lyrics_rel} ({len(cleaned_tags)} sections)")


def test_clean_audio_post_processing(tmp_path: Path):
    """Test clean_audio() using ffmpeg by generating a test sine tone."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[!] Skipping clean_audio test: ffmpeg not on PATH")
        return

    test_wav = tmp_path / "test_input.wav"
    # Generate 3 seconds of 440Hz test sine tone
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:a", "pcm_s24le", str(test_wav)
    ]
    subprocess.check_call(cmd)
    assert test_wav.is_file(), "Failed to generate test audio file"

    # Test clean_audio
    master_flac = tmp_path / "master_clean.flac"
    res = clean_audio(test_wav, start_time=0.5, end_time=2.5, fade_in=0.05, fade_out=0.1, output_flac=master_flac)

    assert master_flac.is_file(), "clean_audio did not produce FLAC"
    assert res["flac"].is_file()
    assert res["mp3"].is_file(), "clean_audio did not produce companion MP3"
    print(f"[✓] Validated clean_audio post-processing on test audio ({master_flac.stat().st_size} bytes)")


def test_stage_direction_normalization():
    """Test stripping parenthetical directions and normalizing section tags."""
    sample = (
        "[Verse 1: Driving Rock]\n"
        "Lines of code across the screen\n"
        "(Dramatic synth riser here)\n\n"
        "[Chorus - Full Band]\n"
        "Root permissions grant the power\n"
        "[Guitar Solo: Shredding Melodic Lead]\n"
        "[Outro: Fade Out Decay]\n"
    )
    cleaned = strip_stage_directions(sample)
    assert "[verse]" in cleaned
    assert "[chorus]" in cleaned
    assert "[guitar solo]" in cleaned
    assert "[outro]" in cleaned
    assert "Driving Rock" not in cleaned
    assert "Dramatic synth riser" not in cleaned
    print("[✓] Validated stage direction normalization and solo preservation")


def test_clean_cli_invocation(tmp_path: Path):
    """Test clean_cli entrypoint using simulated command line arguments."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return

    test_wav = tmp_path / "take_input.wav"
    subprocess.check_call([
        ffmpeg, "-y", "-v", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:a", "pcm_s24le", str(test_wav)
    ])

    out_flac = tmp_path / "custom_master.flac"
    ret = clean_cli([str(test_wav), "0.2", "-e", "1.8", "-o", str(out_flac)])
    assert ret == 0
    assert out_flac.is_file()
    assert out_flac.with_suffix(".mp3").is_file()

    info = get_audio_info(out_flac)
    assert info["duration"] is not None and info["duration"] > 0
    print(f"[✓] Validated clean_cli execution and audio metadata probing (dur={info['duration']:.2f}s)")


def test_directory_auto_increment(tmp_path: Path):
    """Test output directory collision resolution and auto-incrementation."""
    base_out = tmp_path / "take_test"
    base_out.mkdir()
    next_take = resolve_output_directory(base_out)
    assert next_take.name == "take_test_take1"
    next_take.mkdir()
    next_take_2 = resolve_output_directory(base_out)
    assert next_take_2.name == "take_test_take2"
    print("[✓] Validated output directory auto-incrementation")


def test_optional_lyrics_defaults_to_empty(tmp_path: Path):
    """Default to empty lyrics in payload builder and CLI when no lyrics file exists."""
    from unittest.mock import patch

    payload = build_request_payload(style="chicago underground house")
    assert payload["style"] == "chicago underground house"
    assert payload["lyrics"] == ""

    payload_none = build_request_payload(style="chicago underground house", lyrics=None)
    assert payload_none["lyrics"] == ""

    style_path = tmp_path / "style.txt"
    style_path.write_text("chicago underground house\n", encoding="utf-8")

    prev_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        with patch("yue_metal.cli.render_song", return_value={"status": "success", "returncode": 0}) as mock_render:
            ret = render_cli(["-s", str(style_path)])
    finally:
        os.chdir(prev_cwd)

    assert ret == 0
    assert mock_render.call_args.kwargs["lyrics"] == ""
    print("[✓] Validated optional lyrics default to empty string")


def main():
    print("=" * 70)
    print("Running Fast Validation Tests for YuE-Metal Examples & Runtime")
    print("=" * 70)

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        test_example_files_exist_and_validate()
        test_stage_direction_normalization()
        test_clean_audio_post_processing(tmp_path)
        test_clean_cli_invocation(tmp_path)
        test_directory_auto_increment(tmp_path)
        test_optional_lyrics_defaults_to_empty(tmp_path)

    print("\n[SUCCESS] All fast tests passed cleanly!")


if __name__ == "__main__":
    main()
