"""Unit tests for the trace event envelope and schema snapshot (T2.1)."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from careagent.trace.events import (
    EVENT_TYPES,
    SCHEMA_VERSION,
    TS_PATTERN,
    TraceRecord,
    format_ts,
    record_to_line,
    schema_snapshot,
)
from careagent.trace.reader import parse_record

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "trace_schema.json"
TS = "2026-01-02T03:04:05.678Z"


def _valid(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "v": SCHEMA_VERSION,
        "ts": TS,
        "seq": 0,
        "run_id": "run-1",
        "session_id": "s1",
        "step": 0,
        "span_id": "a1",
        "parent_span_id": None,
        "type": "llm.completed",
        "payload": {"input_tokens": 3},
    }
    data.update(overrides)
    return data


def test_schema_snapshot_matches_golden() -> None:
    """FR-O2: the envelope schema snapshot is pinned byte-for-byte by a golden file."""
    rendered = json.dumps(schema_snapshot(), indent=2, ensure_ascii=False) + "\n"
    assert rendered == GOLDEN.read_text(encoding="utf-8")


def test_event_envelope_has_all_documented_types_and_fields() -> None:
    """FR-O2: every documented event type and envelope field is present with strict rules."""
    snapshot = schema_snapshot()
    assert snapshot["schema_version"] == 1
    assert snapshot["event_types"] == list(EVENT_TYPES)
    assert len(EVENT_TYPES) == 22
    for name in (
        "session.started",
        "observation.received",
        "llm.completed",
        "guardrail.evaluated",
        "action.emitted",
        "message.emitted",
        "session.ended",
    ):
        assert name in EVENT_TYPES

    names = [item["name"] for item in snapshot["envelope"]]
    assert names == [
        "v",
        "ts",
        "seq",
        "run_id",
        "session_id",
        "step",
        "span_id",
        "parent_span_id",
        "type",
        "payload",
    ]
    required = {item["name"] for item in snapshot["envelope"] if item["required"]}
    assert required == {
        "ts",
        "seq",
        "run_id",
        "session_id",
        "step",
        "span_id",
        "type",
        "payload",
    }
    with pytest.raises(ValidationError):
        TraceRecord.model_validate(_valid(extra_field=1))


def test_record_round_trips_through_compact_unicode_line() -> None:
    """FR-O2: records serialize to one compact UTF-8 JSON line and parse back equal."""
    record = TraceRecord.model_validate(
        _valid(
            seq=7,
            step=2,
            span_id="a3",
            parent_span_id="a1",
            type="message.emitted",
            payload={"message": "سلام دنیا", "end_session": False},
        )
    )
    line = record_to_line(record)
    assert "\n" not in line
    assert line.startswith('{"v":1,"ts":"2026-01-02T03:04:05.678Z","seq":7,')
    assert ',"payload":{"message":"سلام دنیا","end_session":false}}' in line
    assert ", " not in line
    assert parse_record(line) == record
    assert parse_record(json.loads(line)) == record
    assert record.model_dump(mode="json")["payload"] == {
        "message": "سلام دنیا",
        "end_session": False,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"ts": "2026-01-02T03:04:05Z"},
        {"ts": "2026-01-02 03:04:05.678Z"},
        {"ts": "2026-01-02T03:04:05.678+00:00"},
        {"seq": -1},
        {"run_id": ""},
        {"session_id": ""},
        {"step": -1},
        {"span_id": ""},
        {"type": "not.an.event"},
        {"v": 0},
        {"payload": []},
        {"ts": "not-a-timestamp"},
    ],
)
def test_record_rejects_invalid_envelope_fields(overrides: dict[str, Any]) -> None:
    """FR-O2: bad timestamps, ids, seq/step, versions or types are rejected."""
    with pytest.raises(ValidationError):
        TraceRecord.model_validate(_valid(**overrides))


def test_record_rejects_missing_required_fields() -> None:
    """FR-O2: missing mandatory envelope fields are rejected."""
    for key in ("ts", "seq", "run_id", "session_id", "step", "span_id", "type", "payload"):
        data = _valid()
        del data[key]
        with pytest.raises(ValidationError):
            TraceRecord.model_validate(data)


def test_format_ts_normalizes_to_utc_with_milliseconds() -> None:
    """FR-O2: timestamps are formatted as UTC milliseconds regardless of input zone."""
    naive = datetime(2026, 1, 2, 3, 4, 5, 678901)
    assert format_ts(naive) == TS
    aware = datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=UTC)
    assert format_ts(aware) == TS
    offset = timezone(timedelta(hours=3, minutes=30))
    shifted = datetime(2026, 1, 2, 6, 34, 5, 5000, tzinfo=offset)
    assert format_ts(shifted) == "2026-01-02T03:04:05.005Z"
    assert format_ts(datetime(2026, 1, 2, 3, 4, 5, 999999, tzinfo=UTC)).endswith(".999Z")
    assert re.match(TS_PATTERN, format_ts(datetime(2026, 12, 31, 23, 59, 59))) is not None
