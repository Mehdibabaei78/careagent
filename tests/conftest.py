"""Shared fixtures: offline environment (no API keys, UTF-8) and repo root."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def offline_env() -> Iterator[None]:
    """Remove every ``*_API_KEY`` and force UTF-8 for the duration of a test."""
    saved = dict(os.environ)
    for name in list(os.environ):
        if name.endswith("_API_KEY"):
            del os.environ[name]
    os.environ["PYTHONUTF8"] = "1"
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.fixture
def repo_root() -> Path:
    """Absolute path of the repository root."""
    return REPO_ROOT
