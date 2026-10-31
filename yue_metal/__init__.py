"""
YuE-Metal: Production model harness and Python library for YuE2 music generation on Apple Silicon (MPS), CUDA, and CPU.
"""
from __future__ import annotations

__version__ = "0.1.0"

from yue_metal.render import (
    build_request_payload,
    install_context_budget_guard,
    render_song,
    resolve_output_directory,
    strip_stage_directions,
)
from yue_metal.clean import clean_audio, find_latest_audio, get_audio_info
from yue_metal.bootstrap import bootstrap_workspace, check_prerequisites

__all__ = [
    "__version__",
    "render_song",
    "clean_audio",
    "find_latest_audio",
    "get_audio_info",
    "build_request_payload",
    "resolve_output_directory",
    "strip_stage_directions",
    "install_context_budget_guard",
    "bootstrap_workspace",
    "check_prerequisites",
]
