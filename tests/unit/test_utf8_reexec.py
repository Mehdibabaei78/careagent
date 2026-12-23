"""Subprocess test for the UTF-8 re-exec in the CLI entry point."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _clean_env(utf8_flag: str) -> dict[str, str]:
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.endswith("_API_KEY") and name not in {"PYTHONUTF8", "PYTHONIOENCODING"}
    }
    env["PYTHONUTF8"] = utf8_flag
    env["LOGURU_LEVEL"] = "ERROR"
    return env


@pytest.mark.parametrize("utf8_flag", ["0", "1"])
def test_cli_restarts_in_utf8_mode_and_doctor_succeeds(repo_root: Path, utf8_flag: str) -> None:
    """NFR-7: with PYTHONUTF8=0 or 1, `careagent doctor` ends in UTF-8 mode without errors."""
    env = _clean_env(utf8_flag)
    env["PYTHONPATH"] = str(repo_root / "src")
    done = subprocess.run(
        [sys.executable, "-m", "careagent.cli", "doctor"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "OK   utf8" in done.stdout
    assert "FAIL" not in done.stdout
    assert "WARN api_keys.OPENAI_API_KEY" in done.stdout
    assert "WARN api_keys.ANTHROPIC_API_KEY" in done.stdout
    assert "OK   python" in done.stdout
    assert "OK   tau2_commit" in done.stdout
    assert "OK   config" in done.stdout
