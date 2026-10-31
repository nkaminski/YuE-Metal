#!/usr/bin/env python3
"""
Production inference pipeline, context budgeting, and rendering engine for YuE2 on Apple Silicon (MPS), CUDA, and CPU.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from yue_metal.clean import clean_audio

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SCRIPT_DIR = Path(__file__).resolve().parent.parent


def _ensure_dependencies() -> None:
    """Verify PyTorch and YuE2 dependencies are installed in the active Python environment."""
    missing: list[str] = []
    try:
        import torch  # noqa: F401
    except ImportError:
        missing.append("torch")

    try:
        import yue2  # noqa: F401
    except ImportError:
        missing.append("yue2")

    if missing:
        sys.exit(
            f"[!] Error: Missing required dependencies: {', '.join(missing)} in the active Python environment.\n"
            f"    Active Python interpreter: {sys.executable}\n"
            "    Please run the workspace bootstrapper first:\n"
            "        yue-setup\n"
            "    Or install dependencies in your virtual environment:\n"
            "        pip install -e .\n"
        )


def strip_stage_directions(lyrics: str) -> str:
    """
    Normalize section headers and strip standalone parenthetical stage directions.
    Examples:
      `[Verse 1: Driving Rock]` -> `[verse]`
      `[Pre-Chorus 2 - Building Synths]` -> `[pre-chorus]`
      `[Chorus: Full Band]` -> `[chorus]`
      `(Dramatic sweeping darksynth arpeggios...)` -> removed
    """
    def _clean_tag(match: re.Match) -> str:
        inner = match.group(1).strip()
        base = re.split(r"[:;—]|\s+-\s+", inner, maxsplit=1)[0].strip()
        base = re.sub(r"\s*#?\d+\s*$", "", base).strip().lower()
        return f"[{base}]" if base else match.group(0).lower()

    cleaned = re.sub(r"\[([^\]\n]+)\]", _clean_tag, lyrics)
    cleaned = re.sub(r"(?m)^\s*\([^)\n]+\)\s*\n?", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def build_request_payload(
    style: str | Path | None = None,
    lyrics: str | Path | None = None,
    score_tokens: int = 8000,
    song_tokens: int = 8800,
    cot: str = "full",
    strip_directions: bool = True,
    seed: int | None = None,
    *,
    style_file: str | Path | None = None,
    lyrics_file: str | Path | None = None,
) -> dict[str, Any]:
    """
    Read style and lyrics (from external files or raw strings) and build a native
    YuE2 request dict including explicit `abc_sampling` and `semantic_sampling` token budgets.
    """
    style_input = style if style is not None else style_file
    lyrics_input = lyrics if lyrics is not None else lyrics_file
    if style_input is None:
        raise ValueError("Must provide 'style' or 'style_file'")
    if lyrics_input is None:
        raise ValueError("Must provide 'lyrics' or 'lyrics_file'")

    # 1. Resolve style input
    if isinstance(style_input, Path) or (
        isinstance(style_input, str) and "\n" not in style_input and Path(style_input).is_file()
    ):
        style_path = Path(style_input)
        if not style_path.is_file():
            raise FileNotFoundError(f"Style file not found: {style_input}")
        raw_style = style_path.read_text(encoding="utf-8").strip()
    else:
        raw_style = str(style_input).strip()

    style_clean = re.sub(r"\s+", " ", raw_style).strip()

    # 2. Resolve lyrics input
    if isinstance(lyrics_input, Path) or (
        isinstance(lyrics_input, str) and "\n" not in lyrics_input and Path(lyrics_input).is_file()
    ):
        lyrics_path = Path(lyrics_input)
        if not lyrics_path.is_file():
            raise FileNotFoundError(f"Lyrics file not found: {lyrics_input}")
        raw_lyrics = lyrics_path.read_text(encoding="utf-8").strip()
    else:
        raw_lyrics = str(lyrics_input).strip()

    if strip_directions:
        raw_lyrics = strip_stage_directions(raw_lyrics)

    payload: dict[str, Any] = {
        "style": style_clean,
        "lyrics": raw_lyrics,
        "cot": cot,
        "abc_sampling": {
            "max_tokens": int(score_tokens),
            "min_tokens": min(32, int(score_tokens)),
        },
        "semantic_sampling": {
            "max_tokens": int(song_tokens),
            "min_tokens": min(200, int(song_tokens)),
        },
    }
    if seed is not None:
        payload["seed"] = int(seed)
    return payload


def resolve_output_directory(base_output: Path) -> Path:
    """
    Auto-increment the output directory (e.g., `output_take1`, `output_take2`)
    to prevent YuE2 from raising an error when an output folder already exists.
    """
    base_output = base_output.resolve()
    take_match = re.match(r"^(.*)_take(\d+)$", base_output.name)
    if take_match:
        stem = take_match.group(1)
        counter = int(take_match.group(2))
        candidate = base_output
        while candidate.exists():
            counter += 1
            candidate = base_output.parent / f"{stem}_take{counter}"
        return candidate

    if base_output.name == "output" or base_output.exists():
        counter = 1
        candidate = base_output.parent / f"{base_output.name}_take{counter}"
        while candidate.exists():
            counter += 1
            candidate = base_output.parent / f"{base_output.name}_take{counter}"
        return candidate

    return base_output


def install_context_budget_guard(allow_extrapolation: bool = False) -> None:
    """
    Install an in-memory guard on YuE2's token generator to keep context within
    the model's trained 24,576 RoPE limit without mutating code on disk.
    """
    import yue2.protocol as _proto
    import yue2.sampling as _sampling
    import yue2.pipeline as _pipeline

    orig_generate_tokens = _sampling.generate_tokens

    def _guarded_generate_tokens(model, prefix, sampling, seed, phase, *args, **kwargs):
        negative = kwargs.get("negative")
        max_prefix_len = max(len(prefix), len(negative) if negative is not None else 0)
        native_ctx = _proto.CONTEXT  # 24576

        if not allow_extrapolation:
            available = native_ctx - max_prefix_len
            if available < sampling.min_tokens:
                raise ValueError(
                    f"Prefix length ({max_prefix_len}) leaves only {available} tokens in "
                    f"native {native_ctx} context (< min_tokens={sampling.min_tokens})."
                )
            if sampling.max_tokens > available:
                approx_sec = available / 25.0
                print(
                    f"[Context-Guard] Clamping {phase} max_tokens: {sampling.max_tokens} -> {available} "
                    f"to fit native {native_ctx} RoPE context (prefix={max_prefix_len} tokens"
                    + (f", ~{approx_sec:.1f}s / {approx_sec/60:.1f}m max audio" if phase == "semantic" else "")
                    + ").",
                    file=sys.stderr,
                    flush=True,
                )
                sampling = dataclasses.replace(sampling, max_tokens=available)
        else:
            needed_ctx = max_prefix_len + sampling.max_tokens
            if needed_ctx > _sampling.CONTEXT:
                print(
                    f"[Context-Guard] Extending {phase} AR context in-memory: "
                    f"{_sampling.CONTEXT} -> {needed_ctx} (prefix={max_prefix_len}, max_tokens={sampling.max_tokens}).",
                    file=sys.stderr,
                    flush=True,
                )
                _sampling.CONTEXT = needed_ctx
            if hasattr(model, "config") and getattr(model.config, "max_position_embeddings", 0) < needed_ctx:
                model.config.max_position_embeddings = needed_ctx

        return orig_generate_tokens(model, prefix, sampling, seed, phase, *args, **kwargs)

    _sampling.generate_tokens = _guarded_generate_tokens
    _pipeline.generate_tokens = _guarded_generate_tokens


def render_song(
    style: str | Path,
    lyrics: str | Path,
    output_dir: str | Path = SCRIPT_DIR / "output",
    score_tokens: int = 8000,
    song_tokens: int = 8800,
    cot: str = "full",
    ode_steps: int = 32,
    seed: int | None = None,
    allow_context_extrapolation: bool = False,
    strip_directions: bool = True,
    device: str = "auto",
    model: str = "m-a-p/YuE2-3B",
    vae: str = "m-a-p/YuE2-Vae",
    request_out: Path | None = None,
    clean_master: bool = False,
    clean_start: float = 0.0,
    clean_end: float | None = None,
) -> dict[str, Any]:
    """
    Render a complete song with YuE2 across all four stages directly in Python.

    Returns a dictionary of execution status, output directory, audio files, and metadata:
    {
        "status": "success" | "truncated" | "failed",
        "output_dir": Path,
        "audio_flac": Path | None,
        "audio_files": list[Path],
        "master_flac": Path | None,
        "master_mp3": Path | None,
        "result_json": Path | None,
        "score_abc": Path | None,
        "truncated": dict | bool,
        "returncode": int,
    }
    """
    _ensure_dependencies()

    import torch
    from yue2 import YuE2Pipeline
    from yue2.protocol import GenerationConfig

    if torch.backends.mps.is_available():
        # Alias cuda.empty_cache to mps.empty_cache so internal library offloading flushes MPS allocations
        torch.cuda.empty_cache = torch.mps.empty_cache

    install_context_budget_guard(allow_extrapolation=allow_context_extrapolation)

    payload = build_request_payload(
        style=style,
        lyrics=lyrics,
        score_tokens=score_tokens,
        song_tokens=song_tokens,
        cot=cot,
        strip_directions=strip_directions,
        seed=seed,
    )

    out_dir = resolve_output_directory(Path(output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    if request_out is None:
        req_path = out_dir / "request.json"
    else:
        req_path = Path(request_out).resolve()
        req_path.parent.mkdir(parents=True, exist_ok=True)

    req_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[+] Wrote YuE2 request payload to: {req_path}")

    context_policy = "extrapolate (>24576)" if allow_context_extrapolation else "clamp-to-native (<=24576)"
    print(f"[*] Launching YuE2 inference...")
    print(f"    Output Dir     : {out_dir}")
    print(f"    Token Budgets  : score={score_tokens}, song={song_tokens}")
    print(f"    Context Policy : {context_policy}")

    with YuE2Pipeline.from_pretrained(model, vae=vae, device=device, offload_ar=True) as pipe:
        if ode_steps != 32:
            pipe.generation_config = GenerationConfig(ode_steps=ode_steps)

        # Flush MPS cache before and after synthesis and VAE decode
        orig_synthesize = pipe.synthesize

        def _safe_synthesize(semantic, *args, **kwargs):
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            result = orig_synthesize(semantic, *args, **kwargs)
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            return result

        pipe.synthesize = _safe_synthesize

        print(
            f"[YuE2-Runner] Device: {pipe.device} | Stage-1 budget: {payload.get('abc_sampling', {}).get('max_tokens')} "
            f"| Stage-2 budget: {payload.get('semantic_sampling', {}).get('max_tokens')} "
            f"| Mode: {'extrapolate' if allow_context_extrapolation else 'clamp-to-24576'} "
            f"| AR-Offload: True",
            file=sys.stderr,
            flush=True,
        )

        song = pipe(**payload)
        song.save_artifacts(out_dir)
        truncated = song.truncated

    audio_files = list(out_dir.glob("*.flac")) + list(out_dir.glob("*.wav"))
    audio_exists = len(audio_files) > 0
    main_audio = (
        out_dir / "audio.flac"
        if (out_dir / "audio.flac").is_file()
        else (audio_files[0] if audio_files else None)
    )

    is_truncated = any(truncated.values()) if isinstance(truncated, dict) else bool(truncated)
    if not is_truncated:
        status = "success"
        print(f"\n[+] Render completed successfully! Artifacts saved to: {out_dir}")
        for af in audio_files:
            print(f"    Audio file: {af}")
    elif is_truncated and audio_exists:
        status = "truncated"
        print(
            "\n[!] Note: YuE2 reached its token budget limit, but audio synthesis succeeded!"
        )
        print(f"[+] Artifacts saved to: {out_dir}")
        for af in audio_files:
            print(f"    Audio file: {af}")
    else:
        status = "failed"
        print(f"\n[!] YuE2 render failed (no audio generated in {out_dir}).", file=sys.stderr)

    master_flac = None
    master_mp3 = None
    if audio_exists and clean_master and main_audio:
        try:
            print(f"[*] Post-processing audio master (start={clean_start}s)...")
            cleaned = clean_audio(main_audio, start_time=clean_start, end_time=clean_end)
            master_flac = cleaned.get("flac")
            master_mp3 = cleaned.get("mp3")
            print(f"[✓] Cleaned master audio ready: {master_flac}")
        except Exception as exc:
            print(f"[!] Warning: Audio post-processing failed: {exc}", file=sys.stderr)

    result_json = out_dir / "result.json" if (out_dir / "result.json").is_file() else None
    score_abc = out_dir / "score.abc" if (out_dir / "score.abc").is_file() else None

    return {
        "status": status,
        "output_dir": out_dir,
        "audio_flac": main_audio,
        "audio_files": audio_files,
        "master_flac": master_flac,
        "master_mp3": master_mp3,
        "result_json": result_json,
        "score_abc": score_abc,
        "truncated": truncated,
        "returncode": 0 if status in ("success", "truncated") else 1,
    }


if __name__ == "__main__":
    from yue_metal.cli import render_cli
    sys.exit(render_cli())
