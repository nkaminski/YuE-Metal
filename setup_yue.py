#!/usr/bin/env python3
"""
Environment Setup Script for YuE2 (`setup_yue.py`).

Responsibilities:
1. Check for required system prerequisites (`git`, `git-lfs`, `ffmpeg`) and warn if missing.
2. Create an isolated Python virtual environment (`.venv_yue`).
3. Clone the official `multimodal-art-projection/YuE` repository if it does not exist.
4. Install the `yue2` package into the virtual environment in editable mode (`pip install -e .`).
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_VENV_DIR = SCRIPT_DIR / ".venv_yue"
DEFAULT_REPO_DIR = SCRIPT_DIR / "YuE"
YUE_GIT_URL = "https://github.com/multimodal-art-projection/YuE.git"
REQUIRED_TOOLS = ("git", "git-lfs", "ffmpeg")


def check_prerequisites() -> list[str]:
    """Check for system prerequisites (`git`, `git-lfs`, `ffmpeg`) and warn if any are missing."""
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


def create_virtual_environment(venv_dir: Path) -> Path:
    """Create the isolated Python virtual environment if it doesn't exist and return its python path."""
    venv_python = (
        venv_dir / "Scripts" / "python.exe"
        if sys.platform == "win32"
        else venv_dir / "bin" / "python"
    )

    if not venv_python.exists():
        print(f"[*] Creating virtual environment at: {venv_dir}")
        subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)])
        print("[*] Upgrading pip, setuptools, and wheel in virtual environment...")
        subprocess.check_call(
            [str(venv_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"]
        )
    else:
        print(f"[+] Virtual environment already exists at: {venv_dir}")

    return venv_python


def clone_yue_repository(repo_dir: Path) -> Path:
    """Clone the official `multimodal-art-projection/YuE` repository if it does not exist."""
    if not repo_dir.exists() or not (repo_dir / "pyproject.toml").exists():
        if shutil.which("git") is None:
            raise RuntimeError("Cannot clone YuE repository because 'git' is not installed.")
        if shutil.which("git-lfs") is not None:
            subprocess.run(["git", "lfs", "install"], check=False)

        print(f"[*] Cloning official YuE repository from {YUE_GIT_URL} into {repo_dir}...")
        subprocess.check_call(["git", "clone", "--depth", "1", YUE_GIT_URL, str(repo_dir)])
    else:
        print(f"[+] YuE repository already exists at: {repo_dir}")

    return repo_dir


def install_yue_editable(venv_python: Path, repo_dir: Path) -> None:
    """Install the YuE2 package into the virtual environment in editable mode (`pip install -e .`)."""
    print(f"[*] Installing YuE2 in editable mode (`pip install -e .`) inside {repo_dir}...")
    subprocess.check_call([str(venv_python), "-m", "pip", "install", "-e", "."], cwd=str(repo_dir))

    # Verify import works cleanly
    subprocess.check_call(
        [
            str(venv_python),
            "-c",
            "import yue2; print(f'[+] Verified yue2 installation at: {yue2.__file__}')",
        ]
    )


def bootstrap_workspace(
    venv_dir: Path = DEFAULT_VENV_DIR,
    repo_dir: Path = DEFAULT_REPO_DIR,
) -> tuple[Path, Path]:
    """Run the full YuE2 environment setup pipeline and return (venv_python, repo_dir)."""
    check_prerequisites()
    venv_python = create_virtual_environment(venv_dir.resolve())
    repo_path = clone_yue_repository(repo_dir.resolve())
    install_yue_editable(venv_python, repo_path)
    print("\n[+] YuE2 environment setup complete!")
    print(f"    Virtualenv Python : {venv_python}")
    print(f"    YuE Repository    : {repo_path}")
    return venv_python, repo_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap the isolated Python environment and clone/install YuE2."
    )
    parser.add_argument(
        "--venv-dir",
        type=Path,
        default=DEFAULT_VENV_DIR,
        help=f"Path to the virtual environment directory (default: {DEFAULT_VENV_DIR})",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=DEFAULT_REPO_DIR,
        help=f"Path to the YuE repository directory (default: {DEFAULT_REPO_DIR})",
    )
    args = parser.parse_args()

    try:
        bootstrap_workspace(venv_dir=args.venv_dir, repo_dir=args.repo_dir)
    except Exception as exc:
        sys.exit(f"[!] Setup failed: {exc}")


if __name__ == "__main__":
    main()
