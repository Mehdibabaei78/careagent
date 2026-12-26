"""ID grounding: ID arguments of a write must have been observed (FR-G8)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from careagent.guard.facts import normalize_id

_ID_SUFFIXES = ("_id", "_ids")


def _is_id_key(key: str) -> bool:
    return key == "id" or key.endswith(_ID_SUFFIXES)


def id_arguments(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Yield ``(path, id value)`` for every ID argument, including nested ones."""
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if _is_id_key(str(key)):
                for item in _id_values(child):
                    yield child_path, item
            else:
                yield from id_arguments(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from id_arguments(child, f"{path}[{index}]")


def _id_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                yield item


def ungrounded_ids(arguments: dict[str, Any], text_seen: Any) -> list[tuple[str, str]]:
    """Return ID arguments that never appeared in a tool result or customer message."""
    missing: list[tuple[str, str]] = []
    for path, value in id_arguments(arguments):
        if not normalize_id(value):
            continue
        if not text_seen(value):
            missing.append((path, value))
    return missing
