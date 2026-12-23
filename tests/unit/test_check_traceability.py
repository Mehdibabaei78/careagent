"""Unit tests for scripts/check_traceability.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module() -> ModuleType:
    path = REPO_ROOT / "scripts" / "check_traceability.py"
    spec = importlib.util.spec_from_file_location("check_traceability_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CHECK = _load_module()


SPEC = """\
# Spec

Preamble table that must be ignored.

| Task | Covers |
|---|---|
| T-1 | FR-Z9 |

## Phase 0 — Foundation

| Task | Deliverable | Covers |
|---|---|---|
| T0.1 | thing | NFR-1, NFR-4, FR-A1 |
| T0.2 | other | FR-A2, NFR-2 |

## Phase 1 — Next

| Task | Covers |
|---|---|
| T1.1 | FR-B1, NFR-2 |

Some prose.

## Phase 2 — Later

| Task | Covers |
|---|---|
| T2.1 | FR-C1 |
"""


def _write_test(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def test_parse_covers_exempt_ids_preamble_and_phase_limit() -> None:
    """T0.6: parse_covers skips exempt IDs, preamble tables and phases above the limit."""
    assert CHECK.parse_covers(SPEC, 0) == {"FR-A1", "FR-A2", "NFR-2"}
    assert CHECK.parse_covers(SPEC, 1) == {"FR-A1", "FR-A2", "FR-B1", "NFR-2"}
    assert CHECK.parse_covers(SPEC, 2) == {"FR-A1", "FR-A2", "FR-B1", "FR-C1", "NFR-2"}
    assert "FR-Z9" not in CHECK.parse_covers(SPEC, 5)
    for exempt in ("NFR-1", "NFR-3", "NFR-4"):
        assert exempt not in CHECK.parse_covers(SPEC, 5)


def test_parse_covers_ignores_non_table_lines_and_missing_cells() -> None:
    """T0.6: rows outside the Covers table and short rows are ignored."""
    text = """\
## Phase 0 — X

Prose with FR-NOPE in it.

| Task | Covers |
|---|---|
| T0.1 | FR-OK |

| A | B |
|---|---|
| x | y |
"""
    assert CHECK.parse_covers(text, 0) == {"FR-OK"}


def test_find_test_docstring_ids_only_reads_test_functions(tmp_path: Path) -> None:
    """T0.6: only test* functions in test_*.py files count, not helpers or other files."""
    _write_test(
        tmp_path / "test_one.py",
        '''
def _helper() -> None:
    """FR-HELPER should not count."""


def regular() -> None:
    """FR-REGULAR should not count."""


def test_alpha() -> None:
    """FR-ALPHA and NFR-7 are covered here."""


async def test_beta() -> None:
    """FR-BETA."""
''',
    )
    _write_test(
        tmp_path / "sub" / "test_nested.py",
        'def test_gamma() -> None:\n    """NFR-9."""\n',
    )
    _write_test(tmp_path / "nottest.py", 'def test_hidden() -> None:\n    """FR-HIDDEN."""\n')
    _write_test(tmp_path / "helper.py", 'def test_hidden2() -> None:\n    """FR-HIDDEN2."""\n')

    located = CHECK.find_test_docstring_ids(tmp_path)
    assert set(located) == {"FR-ALPHA", "NFR-7", "FR-BETA", "NFR-9"}
    assert located["FR-ALPHA"] == [f"{tmp_path / 'test_one.py'}:test_alpha"]
    assert located["FR-BETA"] == [f"{tmp_path / 'test_one.py'}:test_beta"]
    assert located["NFR-9"] == [f"{tmp_path / 'sub' / 'test_nested.py'}:test_gamma"]


def test_missing_ids_reports_only_uncovered_ids() -> None:
    """T0.6: missing_ids detects an ID no test docstring mentions."""
    located = {"FR-A1": ["tests/x.py:test_x"], "NFR-2": ["tests/x.py:test_y"]}
    assert CHECK.missing_ids(SPEC, located, 0) == ["FR-A2"]
    assert CHECK.missing_ids(SPEC, {"FR-A1": ["a"], "FR-A2": ["b"]}, 0) == ["NFR-2"]
    assert CHECK.missing_ids(SPEC, {}, 1) == ["FR-A1", "FR-A2", "FR-B1", "NFR-2"]


def test_main_reports_missing_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """T0.6: main exits 1 and names the missing requirement IDs."""
    spec = tmp_path / "SPEC.md"
    spec.write_text(SPEC, encoding="utf-8")
    tests_dir = tmp_path / "tests"
    _write_test(
        tests_dir / "test_a.py",
        'def test_a() -> None:\n    """FR-A1 FR-A2."""\n',
    )
    code = CHECK.main(["--phase", "0", "--spec", str(spec), "--tests", str(tests_dir)])
    out = capsys.readouterr().out
    assert code == 1
    assert out == "Missing traceability for phase 0: NFR-2\n"


def test_main_accepts_when_every_id_is_covered(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """T0.6: main exits 0 with a summary when all IDs of the phase are covered."""
    spec = tmp_path / "SPEC.md"
    spec.write_text(SPEC, encoding="utf-8")
    tests_dir = tmp_path / "tests"
    _write_test(
        tests_dir / "test_a.py",
        'def test_a() -> None:\n    """Covers FR-A1, FR-A2 and NFR-2."""\n',
    )
    code = CHECK.main(["--phase", "0", "--spec", str(spec), "--tests", str(tests_dir)])
    out = capsys.readouterr().out
    assert code == 0
    assert out == "Traceability OK for phase 0: 3 requirement IDs covered.\n"

    code = CHECK.main(["--phase", "1", "--spec", str(spec), "--tests", str(tests_dir)])
    out = capsys.readouterr().out
    assert code == 1
    assert out == "Missing traceability for phase 1: FR-B1\n"


def test_main_defaults_paths_from_repo_root(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """T0.6: without --spec/--tests it reads SPEC_AND_PLAN.md and tests/ from cwd."""
    monkeypatch.chdir(REPO_ROOT)
    code = CHECK.main(["--phase", "0"])
    out = capsys.readouterr().out
    # Phase 0 requires exactly the IDs FR-I1, NFR-7, NFR-8 and FR-B1 (NFR-1/4 exempt).
    assert code == 0, out
    assert out == "Traceability OK for phase 0: 4 requirement IDs covered.\n"


def test_module_constants() -> None:
    """T0.6: the ID pattern and exempt set match the phase-0 contract."""
    assert CHECK.ID_PATTERN.findall("FR-I1 NFR-7 FR-B1 X-FR-9 FR-") == ["FR-I1", "NFR-7", "FR-B1"]
    assert {"NFR-1", "NFR-3", "NFR-4"} == CHECK.EXEMPT_IDS


def test_parse_covers_handles_dash_cell() -> None:
    """T0.6: a task whose Covers cell is an em dash adds no requirement IDs."""
    text = "## Phase 0 — X\n\n| Task | Covers |\n|---|---|\n| T0.6 | — |\n"
    assert CHECK.parse_covers(text, 0) == set()


def test_module_has_main_guard() -> None:
    """T0.6: running the script as __main__ raises SystemExit."""
    source = (REPO_ROOT / "scripts" / "check_traceability.py").read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in source
    assert "raise SystemExit(main())" in source


def test_unused_typing_import_guard() -> None:
    """T0.6: the module exposes tested helpers with the documented signatures."""
    import inspect
    from typing import Any as AnyAlias

    sig: AnyAlias = inspect.signature(CHECK.main)
    assert list(sig.parameters) == ["argv"]
    assert inspect.signature(CHECK.parse_covers).parameters.keys() == {"spec_text", "max_phase"}
