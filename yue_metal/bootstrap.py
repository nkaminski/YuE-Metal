#!/usr/bin/env python3
"""Environment bootstrap utility for YuE2 (`yue_metal.bootstrap`)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VENV_DIR = SCRIPT_DIR / ".venv_yue"
DEFAULT_REPO_DIR = SCRIPT_DIR / "YuE"
YUE_GIT_URL = "https://github.com/multimodal-art-projection/YuE.git"
REQUIRED_TOOLS = ("git", "git-lfs", "ffmpeg")
MIN_PYTHON = (3, 10)
MAX_PYTHON_EXCLUSIVE = (3, 15)
PREFERRED_PYTHON_CANDIDATES = ("python3.14", "python3.13", "python3.12", "python3.11", "python3.10")
SUPPORTED_PYTHON_LABEL = "Python 3.10-3.14 (Python 3.14 recommended)"


def _get_python_version(python_executable: str | Path) -> tuple[int, int] | None:
    """Return the (major, minor) version of a Python executable, or None if unreadable."""
    try:
        output = subprocess.check_output(
            [str(python_executable), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    parts = output.split(".")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        return None
    return (int(parts[0]), int(parts[1]))


def _is_supported_python(version: tuple[int, int] | None) -> bool:
    """Return True if the Python (major, minor) version is supported by YuE2's pinned wheels."""
    return version is not None and MIN_PYTHON <= version < MAX_PYTHON_EXCLUSIVE


def _format_version(version: tuple[int, int] | None) -> str:
    """Format a (major, minor) version tuple for display."""
    return f"{version[0]}.{version[1]}" if version is not None else "unknown"


def find_compatible_python(requested: str | Path | None = None) -> Path:
    """Resolve a compatible Python interpreter (3.10-3.13) for creating the YuE2 virtualenv."""
    if requested is not None:
        resolved = Path(requested) if Path(requested).exists() else (
            Path(found) if (found := shutil.which(str(requested))) else None
        )
        if resolved is None:
            raise RuntimeError(f"Requested Python interpreter not found: {requested}")
        version = _get_python_version(resolved)
        if not _is_supported_python(version):
            raise RuntimeError(
                f"Requested Python interpreter '{resolved}' is Python {_format_version(version)}, "
                f"but YuE2 requires {SUPPORTED_PYTHON_LABEL}."
            )
        return resolved

    current_version = (sys.version_info.major, sys.version_info.minor)
    if _is_supported_python(current_version):
        return Path(sys.executable)

    for candidate in PREFERRED_PYTHON_CANDIDATES:
        found = shutil.which(candidate)
        if found is None:
            continue
        version = _get_python_version(found)
        if _is_supported_python(version):
            print(
                f"[*] Active Python is {current_version[0]}.{current_version[1]} "
                f"(unsupported by YuE2's pinned torch/numpy wheels); "
                f"using Python {_format_version(version)} at {found}."
            )
            return Path(found)

    raise RuntimeError(
        f"Active Python is {current_version[0]}.{current_version[1]}, but YuE2's pinned dependencies "
        f"(torch==2.14.1 on macOS / torch==2.10.0 elsewhere) require {SUPPORTED_PYTHON_LABEL}.\n"
        "    Install Python 3.14 (or 3.12/3.13) and re-run setup:\n"
        "      macOS (Homebrew) : brew install python@3.14\n"
        "      Ubuntu / Debian  : sudo apt-get install python3.14 python3.14-venv\n"
        "    Or specify an interpreter explicitly with: python3 -m yue_metal setup --python /path/to/python3.14"
    )


def check_prerequisites() -> list[str]:
    """Check for required system tools and warn if any are missing."""
    print("[*] Checking system prerequisites...")
    missing: list[str] = []
    for tool in REQUIRED_TOOLS:
        path = shutil.which(tool)
        if path is None:
            missing.append(tool)
            print(f"    [!] WARNING: Prerequisite '{tool}' was not found on PATH.")
        else:
            print(f"    [+] Found '{tool}': {path}")

    if missing:
        print(
            "\n[!] WARNING: Missing system prerequisites detected: "
            + ", ".join(missing)
            + "\n    On macOS, install them via Homebrew: brew install "
            + " ".join(missing)
            + "\n    On Ubuntu/Debian, install them via apt: sudo apt-get install "
            + " ".join(missing)
            + "\n"
        )
    return missing


def create_virtual_environment(
    venv_dir: Path,
    python_executable: str | Path | None = None,
) -> Path:
    """Create or recreate the isolated Python virtual environment and return its python path."""
    base_python = find_compatible_python(python_executable)
    target_version = _get_python_version(base_python)
    venv_python = (
        venv_dir / "Scripts" / "python.exe"
        if sys.platform == "win32"
        else venv_dir / "bin" / "python"
    )

    if venv_python.exists():
        existing_version = _get_python_version(venv_python)
        version_mismatch = python_executable is not None and existing_version != target_version
        if _is_supported_python(existing_version) and not version_mismatch:
            print(
                f"[+] Virtual environment already exists at: {venv_dir} "
                f"(Python {_format_version(existing_version)})"
            )
            return venv_python

        print(
            f"[!] Existing virtual environment at {venv_dir} uses Python {_format_version(existing_version)} "
            f"(incompatible; need {SUPPORTED_PYTHON_LABEL}). Recreating with {base_python}..."
        )
        shutil.rmtree(venv_dir)

    print(
        f"[*] Creating virtual environment at: {venv_dir} "
        f"(Python {_format_version(target_version)} via {base_python})"
    )
    subprocess.check_call([str(base_python), "-m", "venv", str(venv_dir)])
    print("[*] Upgrading pip, setuptools, and wheel in virtual environment...")
    subprocess.check_call(
        [str(venv_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"]
    )
    return venv_python


def clone_yue_repository(repo_dir: Path) -> Path:
    """Clone the official YuE repository if it does not exist."""
    if repo_dir.exists() and (repo_dir / "pyproject.toml").exists():
        print(f"[+] YuE repository already exists at: {repo_dir}")
        return repo_dir

    if shutil.which("git") is None:
        raise RuntimeError("Cannot clone YuE repository because 'git' is not installed.")
    if shutil.which("git-lfs") is not None:
        subprocess.run(["git", "lfs", "install"], check=False)

    print(f"[*] Cloning official YuE repository from {YUE_GIT_URL} into {repo_dir}...")
    subprocess.check_call(["git", "clone", "--depth", "1", YUE_GIT_URL, str(repo_dir)])
    return repo_dir


def install_yue_editable(venv_python: Path, repo_dir: Path) -> None:
    """Install YuE2 and yue-metal in editable mode inside the virtual environment."""
    print(f"[*] Installing YuE2 in editable mode (`pip install -e .`) inside {repo_dir}...")
    subprocess.check_call([str(venv_python), "-m", "pip", "install", "-e", "."], cwd=str(repo_dir))

    if (SCRIPT_DIR / "pyproject.toml").exists():
        print(f"[*] Installing yue-metal in editable mode (`pip install -e .`) inside {SCRIPT_DIR}...")
        subprocess.check_call([str(venv_python), "-m", "pip", "install", "-e", "."], cwd=str(SCRIPT_DIR))

    # Verify import and check hardware backend
    subprocess.check_call(
        [
            str(venv_python),
            "-c",
            "import yue2, yue_metal, torch; "
            "mps_avail = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(); "
            "cuda_avail = torch.cuda.is_available(); "
            "backend = 'Apple Silicon (MPS)' if mps_avail else ('NVIDIA CUDA' if cuda_avail else 'CPU fallback'); "
            "print(f'[+] Verified yue2 installation at: {yue2.__file__}'); "
            "print(f'[+] Verified yue_metal installation at: {yue_metal.__file__}'); "
            "print(f'    PyTorch version: {torch.__version__} | Active backend: {backend}')",
        ]
    )


def bootstrap_workspace(
    venv_dir: Path = DEFAULT_VENV_DIR,
    repo_dir: Path = DEFAULT_REPO_DIR,
    python_executable: str | Path | None = None,
) -> tuple[Path, Path]:
    """Run the full YuE2 environment setup pipeline and return (venv_python, repo_dir)."""
    check_prerequisites()
    resolved_venv = venv_dir.resolve()
    venv_python = create_virtual_environment(resolved_venv, python_executable=python_executable)
    repo_path = clone_yue_repository(repo_dir.resolve())
    install_yue_editable(venv_python, repo_path)
    activate_cmd = (
        f"{resolved_venv}\\Scripts\\activate"
        if sys.platform == "win32"
        else f"source {resolved_venv}/bin/activate"
    )
    print("\n[+] YuE2 environment setup complete!")
    print(f"    Virtualenv Python : {venv_python}")
    print(f"    YuE Repository    : {repo_path}")
    print(f"    Activate with     : {activate_cmd}")
    return venv_python, repo_path


if __name__ == "__main__":
    from yue_metal.cli import setup_cli
    sys.exit(setup_cli())
