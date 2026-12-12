#!/usr/bin/env python3
"""Unit tests for YuE-Metal workspace bootstrap and Python version discovery."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from yue_metal import bootstrap


class TestBootstrapPythonDiscovery(unittest.TestCase):
    """Test compatible Python interpreter discovery and venv validation."""

    def test_find_compatible_python_prefers_latest_supported(self) -> None:
        """Select python3.14 over python3.13/3.12 when available and active is 3.15."""
        fake_315 = type("V", (), {"major": 3, "minor": 15})()
        available = {
            "python3.14": "/opt/bin/python3.14",
            "python3.13": "/opt/bin/python3.13",
            "python3.12": "/opt/bin/python3.12",
        }
        versions = {
            "/opt/bin/python3.14": (3, 14),
            "/opt/bin/python3.13": (3, 13),
            "/opt/bin/python3.12": (3, 12),
        }
        with (
            patch.object(bootstrap.sys, "version_info", fake_315),
            patch.object(bootstrap.shutil, "which", side_effect=available.get),
            patch.object(bootstrap, "_get_python_version", side_effect=versions.get),
        ):
            self.assertEqual(bootstrap.find_compatible_python(), Path("/opt/bin/python3.14"))

    def test_find_compatible_python_falls_back_from_unsupported_active(self) -> None:
        """Select python3.12 when 3.14/3.13 are absent and active interpreter is Python 3.15."""
        fake_315 = type("V", (), {"major": 3, "minor": 15})()
        with (
            patch.object(bootstrap.sys, "version_info", fake_315),
            patch.object(bootstrap.shutil, "which", side_effect=lambda c: "/opt/bin/python3.12" if c == "python3.12" else None),
            patch.object(bootstrap, "_get_python_version", return_value=(3, 12)),
        ):
            self.assertEqual(bootstrap.find_compatible_python(), Path("/opt/bin/python3.12"))

    def test_find_compatible_python_rejects_unsupported_requested(self) -> None:
        """Raise RuntimeError when --python points to an unsupported Python version."""
        with (
            patch.object(bootstrap.shutil, "which", return_value="/opt/bin/python3.15"),
            patch.object(bootstrap, "_get_python_version", return_value=(3, 15)),
            self.assertRaisesRegex(RuntimeError, "Python 3.15"),
        ):
            bootstrap.find_compatible_python("python3.15")

    def test_find_compatible_python_errors_when_none_available(self) -> None:
        """Raise RuntimeError with install guidance when no supported Python is found."""
        fake_315 = type("V", (), {"major": 3, "minor": 15})()
        with (
            patch.object(bootstrap.sys, "version_info", fake_315),
            patch.object(bootstrap.shutil, "which", return_value=None),
            self.assertRaisesRegex(RuntimeError, "brew install python@3.14"),
        ):
            bootstrap.find_compatible_python()

    def test_create_virtual_environment_recreates_incompatible_venv(self) -> None:
        """Recreate an existing venv if it was built with an unsupported Python version."""
        with TemporaryDirectory() as tmpdir:
            venv_dir = Path(tmpdir) / ".venv_yue"
            venv_python = venv_dir / "bin" / "python"
            venv_python.parent.mkdir(parents=True)
            venv_python.write_text("", encoding="utf-8")

            versions = {Path("/opt/bin/python3.12"): (3, 12), venv_python: (3, 15)}
            with (
                patch.object(bootstrap, "find_compatible_python", return_value=Path("/opt/bin/python3.12")),
                patch.object(bootstrap, "_get_python_version", side_effect=lambda p: versions.get(Path(p))),
                patch.object(bootstrap.subprocess, "check_call") as mock_call,
            ):
                result = bootstrap.create_virtual_environment(venv_dir)

            self.assertEqual(result, venv_python)
            self.assertEqual(mock_call.call_count, 2)
            self.assertEqual(mock_call.call_args_list[0].args[0], ["/opt/bin/python3.12", "-m", "venv", str(venv_dir)])


if __name__ == "__main__":
    unittest.main()
