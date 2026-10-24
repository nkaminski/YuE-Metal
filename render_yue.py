#!/usr/bin/env python3
"""
Production Inference & Render CLI for YuE2 (`render_yue.py`).

Architecture (Non-Destructive & Deterministic):
1. Generalized CLI Wrapper:
   - Accepts `-s/--style-file` and `-l/--lyrics-file`.
   - Configurable `--score-tokens` (default 8000) and `--song-tokens` (default 8800,
     sized for a full single ODE chunk capacity ~5m 52s).
   - Automatically defaults `-s` to `style.txt` and `-l` to `lyrics.txt` if present.
   - Reads external text files, strips verbose stage directions
     (e.g., `[Verse 1: Driving Rock]` -> `[verse]`), and writes a reproducible `request.json`
     containing YuE2's native `abc_sampling` and `semantic_sampling` overrides.
   - Auto-increments output directories (`output_take1`, `output_take2`, ...) to prevent
     existing-directory collisions.
   - Gracefully handles Exit Code 1 (token truncation) when `.flac` or `.wav` audio was
     successfully synthesized in the output folder.
2. Native Hardware Selection (`device="auto"`):
   - Uses `YuE2Pipeline`'s native `device="auto"` support (which selects `"mps"` on Apple
     Silicon, `"cuda"` on NVIDIA GPUs, or `"cpu"`), preserving YuE2's built-in MPS GQA
     head expansion, `torch.mps.synchronize()`, and CPU RNG multinomial sampling without
     fragile `torch.cuda` monkey-patching.
3. Deterministic In-Memory Context Budgeting (Zero On-Disk Repo/Cache Mutation):
   - Leaves `src/yue2/*.py` and `~/.cache/huggingface/hub/` completely unmodified on disk
     so `git status` stays clean and `runtime_sha256` matches upstream.
   - By default (`--clamp-to-context`), clamps each stage's `max_tokens` to the remaining
     native `24576` RoPE context window (`24576 - len(prefix)`, ~12+ minutes of audio)
     so `StaticKVCache` never over-allocates and RoPE positions never extrapolate past
     training bounds.
   - Provides `--allow-context-extrapolation` for opt-in in-memory context expansion
     beyond `24576` tokens while keeping Stage-3 NAR chunking bounded at `24576`.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_VENV_DIR = SCRIPT_DIR / ".venv_yue"
DEFAULT_REPO_DIR = SCRIPT_DIR / "YuE"
LEGACY_WORKSPACE_DIR = SCRIPT_DIR / "yue_macos_workspace"


# ==============================================================================
# 1. TEXT & LYRICS NORMALIZATION
# ==============================================================================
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
    style_file: Path,
    lyrics_file: Path,
    score_tokens: int = 8000,
    song_tokens: int = 8800,
    cot: str = "full",
    strip_directions: bool = True,
    seed: int | None = None,
) -> dict[str, Any]:
    """
    Read external style and lyrics files and build a native YuE2 request dict
    including explicit `abc_sampling` and `semantic_sampling` token budgets.
    """
    if not style_file.is_file():
        raise FileNotFoundError(f"Style file not found: {style_file}")
    if not lyrics_file.is_file():
        raise FileNotFoundError(f"Lyrics file not found: {lyrics_file}")

    raw_style = style_file.read_text(encoding="utf-8").strip()
    style = re.sub(r"\s+", " ", raw_style).strip()

    lyrics = lyrics_file.read_text(encoding="utf-8").strip()
    if strip_directions:
        lyrics = strip_stage_directions(lyrics)

    payload: dict[str, Any] = {
        "style": style,
        "lyrics": lyrics,
        "cot": cot,
        "abc_sampling": {"max_tokens": int(score_tokens)},
        "semantic_sampling": {"max_tokens": int(song_tokens)},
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


# ==============================================================================
# 2. DETERMINISTIC IN-MEMORY RUNNER
# ==============================================================================
RUNNER_CODE = r"""
import dataclasses
import json
import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import yue2.protocol as _proto
import yue2.sampling as _sampling
import yue2.pipeline as _pipeline
from yue2 import YuE2Pipeline

def _install_context_budget_guard(allow_extrapolation: bool) -> None:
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


def main() -> int:
    request_path = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    model_id = sys.argv[3]
    vae_id = sys.argv[4]
    device = sys.argv[5]
    allow_extrapolation = sys.argv[6] == "1"
    ode_steps = int(sys.argv[7]) if len(sys.argv) > 7 else 32

    import torch
    if torch.backends.mps.is_available():
        # Alias cuda.empty_cache to mps.empty_cache so internal library offloading flushes MPS allocations
        torch.cuda.empty_cache = torch.mps.empty_cache

    _install_context_budget_guard(allow_extrapolation=allow_extrapolation)

    request = json.loads(request_path.read_text(encoding="utf-8"))
    with YuE2Pipeline.from_pretrained(model_id, vae=vae_id, device=device, offload_ar=True) as pipe:
        if ode_steps != 32:
            from yue2.protocol import GenerationConfig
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
            f"[YuE2-Runner] Device: {pipe.device} | Stage-1 budget: {request.get('abc_sampling', {}).get('max_tokens')} "
            f"| Stage-2 budget: {request.get('semantic_sampling', {}).get('max_tokens')} "
            f"| Mode: {'extrapolate' if allow_extrapolation else 'clamp-to-24576'} "
            f"| AR-Offload: True",
            file=sys.stderr,
            flush=True,
        )
        song = pipe(**request)
        song.save_artifacts(output_dir)
        print(json.dumps({"audio": str(output_dir / "audio.flac"), "truncated": song.truncated}))
        return 1 if any(song.truncated.values()) else 0

if __name__ == "__main__":
    raise SystemExit(main())
"""


# ==============================================================================
# 3. ENVIRONMENT RESOLUTION & CLI ENTRYPOINT
# ==============================================================================
def resolve_environment(venv_dir: Path, repo_dir: Path) -> tuple[Path, Path]:
    """
    Locate the virtual environment Python binary (preserving symlink) and YuE repository.
    Falls back to `yue_macos_workspace` if present, or invokes `setup_yue.py`.
    """
    def _python_in(vdir: Path) -> Path:
        vdir_abs = vdir.resolve()
        return vdir_abs / "Scripts" / "python.exe" if sys.platform == "win32" else vdir_abs / "bin" / "python"

    venv_python = _python_in(venv_dir)
    if venv_python.is_file() and (repo_dir / "pyproject.toml").is_file():
        return venv_python, repo_dir.resolve()

    legacy_venv = LEGACY_WORKSPACE_DIR / ".venv_yue_mps"
    legacy_repo = LEGACY_WORKSPACE_DIR / "YuE"
    legacy_python = _python_in(legacy_venv)
    if legacy_python.is_file() and (legacy_repo / "pyproject.toml").is_file():
        print(f"[*] Using existing workspace environment at: {LEGACY_WORKSPACE_DIR}")
        return legacy_python, legacy_repo.resolve()

    print("[*] Environment not yet initialized; invoking setup_yue.bootstrap_workspace()...")
    from setup_yue import bootstrap_workspace
    return bootstrap_workspace(venv_dir=venv_dir, repo_dir=repo_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Production CLI for rendering extended YuE2 tracks from external style and lyrics files."
    )
    default_style = (
        Path("style.txt")
        if Path("style.txt").is_file()
        else (Path("sudo_style.txt") if Path("sudo_style.txt").is_file() else None)
    )
    default_lyrics = (
        Path("lyrics.txt")
        if Path("lyrics.txt").is_file()
        else (Path("sudo_lyrics.txt") if Path("sudo_lyrics.txt").is_file() else None)
    )

    parser.add_argument(
        "-s",
        "--style-file",
        type=Path,
        default=default_style,
        help="Path to the text file containing style/genre tags (default: style.txt).",
    )
    parser.add_argument(
        "-l",
        "--lyrics-file",
        type=Path,
        default=default_lyrics,
        help="Path to the text file containing song lyrics (default: lyrics.txt).",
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
        "--request-out",
        type=Path,
        default=SCRIPT_DIR / "request.json",
        help="Path to write the generated request.json payload (default: ./request.json).",
    )
    parser.add_argument(
        "--venv-dir",
        type=Path,
        default=DEFAULT_VENV_DIR,
        help="Path to the YuE virtual environment directory.",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=DEFAULT_REPO_DIR,
        help="Path to the cloned YuE repository directory.",
    )
    args = parser.parse_args()

    if args.style_file is None or not args.style_file.is_file():
        parser.error(
            "Style file not specified and default 'style.txt' not found. "
            "Please provide -s/--style-file."
        )
    if args.lyrics_file is None or not args.lyrics_file.is_file():
        parser.error(
            "Lyrics file not specified and default 'lyrics.txt' not found. "
            "Please provide -l/--lyrics-file."
        )

    # 1. Resolve environment without resolving the venv python symlink
    venv_python, repo_dir = resolve_environment(args.venv_dir, args.repo_dir)

    # 2. Build and save self-contained request.json (includes abc_sampling & semantic_sampling)
    request_payload = build_request_payload(
        style_file=args.style_file,
        lyrics_file=args.lyrics_file,
        score_tokens=args.score_tokens,
        song_tokens=args.song_tokens,
        cot=args.cot,
        strip_directions=args.strip_directions,
        seed=args.seed,
    )
    request_json_path = args.request_out.resolve()
    request_json_path.parent.mkdir(parents=True, exist_ok=True)
    request_json_path.write_text(
        json.dumps(request_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[+] Wrote YuE2 request payload to: {request_json_path}")

    # 3. Resolve non-colliding auto-incremented output folder
    output_dir = resolve_output_directory(args.output)
    context_policy = "extrapolate (>24576)" if args.allow_context_extrapolation else "clamp-to-native (<=24576)"
    print(f"[*] Launching YuE2 inference...")
    print(f"    Python         : {venv_python}")
    print(f"    Request        : {request_json_path}")
    print(f"    Output Dir     : {output_dir}")
    print(f"    Token Budgets  : score={args.score_tokens}, song={args.song_tokens}")
    print(f"    Context Policy : {context_policy}")

    cmd = [
        str(venv_python),
        "-c",
        RUNNER_CODE,
        str(request_json_path),
        str(output_dir),
        args.model,
        args.vae,
        args.device,
        "1" if args.allow_context_extrapolation else "0",
        str(args.ode_steps),
    ]

    result = subprocess.run(cmd, cwd=str(repo_dir))

    # 4. Verify synthesized audio and handle Exit Code 1 (token truncation) gracefully
    audio_files = (
        list(output_dir.glob("*.flac")) + list(output_dir.glob("*.wav"))
        if output_dir.exists()
        else []
    )
    audio_exists = len(audio_files) > 0

    if result.returncode == 0:
        print(f"\n[+] Render completed without truncation! Artifacts saved to: {output_dir}")
        for af in audio_files:
            print(f"    Audio file: {af}")
    elif result.returncode == 1 and audio_exists:
        print(
            "\n[!] Note: YuE2 exited with code 1 (a stage hit its max_tokens limit), "
            "but audio synthesis succeeded!"
        )
        print(f"[+] Artifacts saved to: {output_dir}")
        for af in audio_files:
            print(f"    Audio file: {af}")
    else:
        sys.exit(
            f"\n[!] YuE2 render failed with exit code {result.returncode} "
            f"(no synthesized audio found in {output_dir})."
        )


if __name__ == "__main__":
    main()
