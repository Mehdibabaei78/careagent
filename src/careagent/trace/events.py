"""Typed trace events and the versioned JSONL envelope (FR-O2, T2.1).

Every line of a trace file is one event: the envelope defined in SPEC
Appendix C followed by a free-form JSON payload. Free-form only means the
schema is documented per event type rather than modelled as a discriminated
union; the envelope itself is strict (unknown keys are rejected) so a typo in
a writer can never silently corrupt the file.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION: Final[int] = 1

EventType = Literal[
    "session.started",
    "observation.received",
    "llm.completed",
    "llm.retried",
    "react.thought",
    "react.missing_thought",
    "react.extra_calls_dropped",
    "action.proposed",
    "guardrail.evaluated",
    "guardrail.flagged",
    "guardrail.error",
    "evidence.requested",
    "confirmation.judged",
    "approval.requested",
    "approval.shadowed",
    "approval.decided",
    "action.emitted",
    "message.emitted",
    "handoff.created",
    "limit.reached",
    "error.raised",
    "session.ended",
]

EVENT_TYPES: tuple[str, ...] = get_args(EventType)

TS_PATTERN: Final[str] = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$"


def format_ts(moment: datetime) -> str:
    """Format a datetime as UTC with millisecond precision (...mmmZ)."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    utc = moment.astimezone(UTC)
    return f"{utc.strftime('%Y-%m-%dT%H:%M:%S')}.{utc.microsecond // 1000:03d}Z"


class TraceRecord(BaseModel):
    """One complete trace line: the envelope plus the event payload."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    v: int = Field(default=SCHEMA_VERSION, ge=1)
    ts: str = Field(pattern=TS_PATTERN)
    seq: int = Field(ge=0)
    run_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    step: int = Field(ge=0)
    span_id: str = Field(min_length=1)
    parent_span_id: str | None = None
    type: EventType
    payload: dict[str, Any]


def record_to_line(record: TraceRecord) -> str:
    """Serialize a record to one compact UTF-8 JSON line (no newline)."""
    data = record.model_dump(mode="json")
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def schema_snapshot() -> dict[str, Any]:
    """Return the versioned schema snapshot used by the golden test."""
    return {
        "schema_version": SCHEMA_VERSION,
        "event_types": list(EVENT_TYPES),
        "envelope": [
            {"name": name, "required": field.is_required()}
            for name, field in TraceRecord.model_fields.items()
        ],
    }
