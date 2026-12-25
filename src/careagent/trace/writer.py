"""Append-only JSONL trace writer with per-session files (FR-O1, FR-O9, T2.2).

Each session gets its own file at runs/<run_id>/traces/<session_id>.jsonl.
There is no mutable module-level state: every recorder and writer owns its
locks and counters, so parallel sessions behave exactly like sequential ones
(NFR-6). A write failure never propagates into a session: it increments a
counter, warns once, and the session continues.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import threading
import uuid
import warnings
from collections.abc import Callable
from datetime import UTC
from pathlib import Path
from typing import Final, TextIO

from careagent.core.models import TraceEvent
from careagent.core.ports import Clock, SystemClock
from careagent.trace.events import SCHEMA_VERSION, TraceRecord, format_ts, record_to_line
from careagent.trace.redact import redact_payload

_SAFE_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_RESERVED_NAMES: Final[frozenset[str]] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


class TraceWriteWarning(UserWarning):
    """Emitted once when trace writes start failing (FR-O9)."""


def safe_session_filename(session_id: str) -> str:
    """Return a filesystem-safe file stem that is unique per session id.

    Task ids in tau-bench contain '|', '[' and ']', which are illegal or
    unsafe in Windows paths, so they are never used as file names. A simple
    safe id is kept verbatim; anything else is sanitized and suffixed with a
    short hash of the original id so two different ids never collide.
    """
    if (
        _SAFE_NAME_RE.match(session_id)
        and session_id.lower() not in _RESERVED_NAMES
        and session_id not in {".", ".."}
    ):
        return session_id
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", session_id).strip("_")[:48] or "session"
    digest = hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:12]
    return f"{cleaned}-{digest}"


def new_run_id(clock: Clock | None = None) -> str:
    """Create a fresh, sortable run id (UTC timestamp plus random suffix)."""
    now = (clock or SystemClock()).now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    stamp = now.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _next_seq(path: Path) -> int:
    """Continue seq numbering when appending to an existing trace file."""
    if not path.is_file():
        return 0
    highest = -1
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                seq = data.get("seq") if isinstance(data, dict) else None
                if isinstance(seq, int) and seq > highest:
                    highest = seq
    except OSError:
        return 0
    return highest + 1


class JsonlTraceWriter:
    """Trace sink that appends one JSON line per event to one session file."""

    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        session_id: str,
        redact_pii: bool = True,
        clock: Clock | None = None,
        on_error: Callable[[], None] | None = None,
    ) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.session_id = session_id
        self.redact_pii = redact_pii
        self._clock = clock if clock is not None else SystemClock()
        self._on_error = on_error
        self._lock = threading.Lock()
        self._handle: TextIO | None = None
        self._seq = _next_seq(self.path)
        self._write_errors = 0
        self._warned = False

    @property
    def write_errors(self) -> int:
        return self._write_errors

    @property
    def next_seq(self) -> int:
        return self._seq

    def _open(self) -> TextIO:
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8", newline="\n")
        return self._handle

    def emit(self, event: TraceEvent) -> None:
        """Write one event, flushing it immediately; never raise to the caller."""
        with self._lock:
            try:
                record = TraceRecord(
                    v=SCHEMA_VERSION,
                    ts=format_ts(self._clock.now()),
                    seq=self._seq,
                    run_id=self.run_id,
                    session_id=self.session_id,
                    step=event.step,
                    span_id=event.span_id,
                    parent_span_id=event.parent_span_id,
                    type=event.type,  # type: ignore[arg-type]
                    payload=redact_payload(event.payload, pii=self.redact_pii),
                )
                line = record_to_line(record)
                handle = self._open()
                handle.write(line + "\n")
                handle.flush()
                self._seq += 1
            except Exception as exc:  # FR-O9: never crash a session
                self._write_errors += 1
                if self._on_error is not None:
                    self._on_error()
                if not self._warned:
                    self._warned = True
                    warnings.warn(
                        f"trace write failed for session {self.session_id!r}: {exc}; "
                        "continuing without this event",
                        TraceWriteWarning,
                        stacklevel=2,
                    )

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                with contextlib.suppress(OSError):
                    self._handle.close()
                self._handle = None

    def __enter__(self) -> JsonlTraceWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class TraceRecorder:
    """Owns one run directory and hands out one writer per session."""

    def __init__(
        self,
        runs_dir: str | Path = "runs",
        *,
        run_id: str | None = None,
        redact_pii: bool = True,
        clock: Clock | None = None,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self._clock = clock if clock is not None else SystemClock()
        self.run_id = run_id if run_id is not None else new_run_id(self._clock)
        self.run_dir = self.runs_dir / self.run_id
        self.traces_dir = self.run_dir / "traces"
        self.redact_pii = redact_pii
        self._lock = threading.Lock()
        self._writers: dict[str, JsonlTraceWriter] = {}
        self._recorder_errors = 0
        self._recorder_error_lock = threading.Lock()

    def trace_path(self, session_id: str) -> Path:
        """Return the path a session's trace is (or will be) written to."""
        return self.traces_dir / f"{safe_session_filename(session_id)}.jsonl"

    def for_session(self, session_id: str) -> JsonlTraceWriter:
        """Return the writer for session_id, creating it once."""
        with self._lock:
            existing = self._writers.get(session_id)
            if existing is not None:
                return existing
            writer = JsonlTraceWriter(
                self.trace_path(session_id),
                run_id=self.run_id,
                session_id=session_id,
                redact_pii=self.redact_pii,
                clock=self._clock,
                on_error=self._count_error,
            )
            self._writers[session_id] = writer
            return writer

    def _count_error(self) -> None:
        with self._recorder_error_lock:
            self._recorder_errors += 1

    @property
    def write_errors(self) -> int:
        return self._recorder_errors

    @property
    def session_ids(self) -> list[str]:
        with self._lock:
            return list(self._writers)

    def close(self) -> None:
        """Close every open session file (idempotent)."""
        with self._lock:
            writers = list(self._writers.values())
        for writer in writers:
            writer.close()
