"""Check that every requirement ID of phases 0..N appears in a test docstring.

Reads the "Covers" column of the task tables for Phase 0 through Phase N of
`SPEC_AND_PLAN.md` and compares it with requirement IDs found in the
docstrings of test functions under `tests/`.
"""

from __future__ import annotations

import argparse
import ast
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

ID_PATTERN = re.compile(r"(?<![A-Za-z0-9-])(?:FR|NFR)-[A-Z0-9]+\b")
PHASE_HEADING = re.compile(r"^## Phase (\d+)\b.*$", re.MULTILINE)
EXEMPT_IDS = frozenset({"NFR-1", "NFR-3", "NFR-4"})


def _phase_sections(spec_text: str) -> list[tuple[int, str]]:
    matches = list(PHASE_HEADING.finditer(spec_text))
    sections: list[tuple[int, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(spec_text)
        sections.append((int(match.group(1)), spec_text[match.start() : end]))
    return sections


def _covers_cells(section: str) -> list[str]:
    cells: list[str] = []
    covers_index: int | None = None
    for raw_line in section.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            covers_index = None
            continue
        columns = [column.strip() for column in line.strip("|").split("|")]
        if covers_index is None:
            for index, column in enumerate(columns):
                if column == "Covers":
                    covers_index = index
                    break
            continue
        if all(set(column) <= {"-", ":", " "} for column in columns):
            continue
        if covers_index < len(columns):
            cells.append(columns[covers_index])
    return cells


def parse_covers(spec_text: str, max_phase: int) -> set[str]:
    """Requirement IDs covered by the tasks of Phase 0..max_phase."""
    found: set[str] = set()
    for phase, section in _phase_sections(spec_text):
        if phase > max_phase:
            continue
        for cell in _covers_cells(section):
            found.update(ID_PATTERN.findall(cell))
    found -= EXEMPT_IDS
    return found


def find_test_docstring_ids(tests_dir: Path) -> dict[str, list[str]]:
    """Map each requirement ID to the test functions whose docstring mention it."""
    located: dict[str, list[str]] = {}
    for path in sorted(tests_dir.rglob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test"):
                continue
            docstring = ast.get_docstring(node) or ""
            for req_id in ID_PATTERN.findall(docstring):
                located.setdefault(req_id, []).append(f"{path}:{node.name}")
    return located


def missing_ids(
    spec_text: str,
    located: Mapping[str, Sequence[str]],
    max_phase: int,
) -> list[str]:
    """Required IDs that no test docstring mentions, sorted."""
    required = parse_covers(spec_text, max_phase)
    return sorted(req_id for req_id in required if req_id not in located)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, required=True, help="Highest phase to check.")
    parser.add_argument(
        "--spec",
        type=Path,
        default=Path("SPEC_AND_PLAN.md"),
        help="Path to SPEC_AND_PLAN.md.",
    )
    parser.add_argument(
        "--tests",
        type=Path,
        default=Path("tests"),
        help="Directory containing the test suite.",
    )
    args = parser.parse_args(argv)
    spec_text = args.spec.read_text(encoding="utf-8")
    required = parse_covers(spec_text, args.phase)
    located = find_test_docstring_ids(args.tests)
    missing = missing_ids(spec_text, located, args.phase)
    if missing:
        print(f"Missing traceability for phase {args.phase}: {', '.join(missing)}")
        return 1
    print(f"Traceability OK for phase {args.phase}: {len(required)} requirement IDs covered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
