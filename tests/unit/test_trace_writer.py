"""Unit tests for the append-only JSONL writer and recorder (T2.2)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import threading
import warnings
from datetime import UTC, datetime
from pathlib import Path

from careagent.core.models import TraceEvent
from careagent.trace.reader import read_records
from careagent.trace.writer import (
    JsonlTraceWriter,
    TraceRecorder,
    TraceWriteWarning,
    new_run_id,
    safe_session_filename,
)

NOW = datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=UTC)
TS = "2026-01-02T03:04:05.678Z"


class FixedClock:
    def __init__(self, now: datetime = NOW) -> None:
        self._now = now

    def now(self) -> datetime:
        return self._now


def _event(step: int = 0, text: str = "hello") -> TraceEvent:
    return TraceEvent(
        type="observation.received",
        step=step,
        span_id="a1",
        parent_span_id=None,
        payload={"observation": "customer_said", "text": text},
    )


def test_writer_appends_utf8_jsonl_and_continues_seq(tmp_path: Path) -> None:
    """FR-O1: events are appended as UTF-8 JSONL lines with contiguous seq numbers."""
    path = tmp_path / "runs" / "run-1" / "traces" / "s1.jsonl"
    with JsonlTraceWriter(path, run_id="run-1", session_id="s1", clock=FixedClock()) as writer:
        assert writer.next_seq == 0
        writer.emit(_event(0, "سلام"))
        writer.emit(_event(1, "second"))
        writer.emit(_event(2, "third"))
        assert writer.write_errors == 0
        assert writer.next_seq == 3

    raw = path.read_bytes()
    assert raw.endswith(b"\n")
    assert b"\r\n" not in raw
    lines = raw.decode("utf-8").splitlines()
    assert len(lines) == 3
    decoded = [json.loads(line) for line in lines]
    assert [item["seq"] for item in decoded] == [0, 1, 2]
    assert [item["step"] for item in decoded] == [0, 1, 2]
    assert all(item["v"] == 1 and item["ts"] == TS for item in decoded)
    assert all(item["run_id"] == "run-1" and item["session_id"] == "s1" for item in decoded)
    assert all(item["span_id"] == "a1" and item["parent_span_id"] is None for item in decoded)
    assert "سلام" in lines[0]
    assert decoded[0]["type"] == "observation.received"

    with JsonlTraceWriter(path, run_id="run-1", session_id="s1", clock=FixedClock()) as again:
        assert again.next_seq == 3
        again.emit(_event(3, "fourth"))
    records = read_records(path)
    assert len(records) == 4
    assert [record.seq for record in records] == [0, 1, 2, 3]


def test_writer_flushes_each_event_before_process_exit(tmp_path: Path) -> None:
    """FR-O1: every emitted event is flushed immediately, even without close()."""
    path = tmp_path / "traces" / "s1.jsonl"
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from careagent.core.models import TraceEvent\n"
        "from careagent.trace.writer import JsonlTraceWriter\n"
        "w = JsonlTraceWriter(Path(sys.argv[1]), run_id='run', session_id='s1')\n"
        "for i in range(3):\n"
        "    w.emit(TraceEvent(type='llm.retried', step=i, payload={'i': i}))\n"
        "os._exit(0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert [json.loads(line)["seq"] for line in lines] == [0, 1, 2]


def test_writer_redacts_payload_when_redact_pii_is_enabled(tmp_path: Path) -> None:
    """FR-O6: the writer redacts secrets always and PII when redact_pii is true."""
    path = tmp_path / "traces" / "s1.jsonl"
    event = TraceEvent(
        type="observation.received",
        step=0,
        payload={"text": "mail me at jane@example.com key sk-abcdefgh1234"},
    )
    with JsonlTraceWriter(
        path, run_id="run", session_id="s1", clock=FixedClock(), redact_pii=True
    ) as writer:
        writer.emit(event)
    line = path.read_text(encoding="utf-8")
    assert "jane@example.com" not in line
    assert "sk-abcdefgh1234" not in line
    assert "[REDACTED_SECRET]" in line
    assert "[REDACTED_PII]" not in line
    assert "[REDACTED_EMAIL]" in line

    other = tmp_path / "traces" / "s2.jsonl"
    with JsonlTraceWriter(
        other, run_id="run", session_id="s2", clock=FixedClock(), redact_pii=False
    ) as writer:
        writer.emit(event)
    kept = other.read_text(encoding="utf-8")
    assert "jane@example.com" in kept
    assert "sk-abcdefgh1234" not in kept


def test_safe_session_filename_keeps_safe_ids_and_hashes_others() -> None:
    """FR-O1: trace file names are filesystem-safe and unique per session id."""
    assert safe_session_filename("abc_DEF-123") == "abc_DEF-123"
    for raw in ("[a]|b", "CON", "con", "..", "", "has space", "sq[1]|1", "x" * 200):
        name = safe_session_filename(raw)
        assert "[" not in name and "]" not in name and "|" not in name
        assert " " not in name and "/" not in name and "\\" not in name
        assert len(name) <= 61
        assert "." not in name
    assert safe_session_filename("[a]|b") == ("a_b-" + hashlib.sha1(b"[a]|b").hexdigest()[:12])
    assert safe_session_filename("CON") == "CON-" + hashlib.sha1(b"CON").hexdigest()[:12]
    assert safe_session_filename("") == "session-" + hashlib.sha1(b"").hexdigest()[:12]
    assert safe_session_filename("..") == "session-" + hashlib.sha1(b"..").hexdigest()[:12]
    assert safe_session_filename("[a]|b") != safe_session_filename("[a]b")


def test_new_run_id_is_sortable_timestamp_plus_suffix() -> None:
    """FR-O1: run ids combine a UTC timestamp with a random suffix."""
    first = new_run_id(FixedClock())
    second = new_run_id(FixedClock())
    assert re.fullmatch(r"20260102T030405Z-[0-9a-f]{8}", first)
    assert re.fullmatch(r"20260102T030405Z-[0-9a-f]{8}", second)
    assert first != second
    naive = new_run_id(FixedClock(datetime(2026, 1, 2, 3, 4, 5)))
    assert naive.startswith("20260102T030405Z-")


def test_recorder_groups_sessions_under_one_run(tmp_path: Path) -> None:
    """FR-O1: the recorder maps each session to its own file under runs/<run_id>/traces."""
    recorder = TraceRecorder(tmp_path / "runs", run_id="run-1", clock=FixedClock())
    assert recorder.run_dir == tmp_path / "runs" / "run-1"
    assert recorder.traces_dir == tmp_path / "runs" / "run-1" / "traces"
    assert recorder.trace_path("s1") == recorder.traces_dir / "s1.jsonl"
    first = recorder.for_session("s1")
    assert recorder.for_session("s1") is first
    second = recorder.for_session("[x]|y")
    assert second is not first
    assert recorder.session_ids == ["s1", "[x]|y"]
    assert recorder.write_errors == 0
    first.emit(_event())
    second.emit(_event())
    recorder.close()
    recorder.close()
    assert len(read_records(recorder.trace_path("s1"))) == 1
    assert len(read_records(recorder.trace_path("[x]|y"))) == 1
    assert recorder.write_errors == 0


def test_writer_never_crashes_and_warns_once_on_write_failure(tmp_path: Path) -> None:
    """FR-O9: a write failure counts, warns once and lets the session continue."""
    bad_path = tmp_path / "traces" / "blocked.jsonl"
    bad_path.mkdir(parents=True)
    errors: list[int] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        writer = JsonlTraceWriter(
            bad_path,
            run_id="run",
            session_id="bad",
            clock=FixedClock(),
            on_error=lambda: errors.append(1),
        )
        for _ in range(3):
            writer.emit(_event())
        writer.close()
    assert writer.write_errors == 3
    assert len(errors) == 3
    trace_warnings = [w for w in caught if issubclass(w.category, TraceWriteWarning)]
    assert len(trace_warnings) == 1
    text = str(trace_warnings[0].message)
    assert "trace write failed for session 'bad'" in text
    assert "continuing without this event" in text


def test_recorder_counts_errors_from_its_writers(tmp_path: Path) -> None:
    """FR-O9: recorder.write_errors aggregates failures across session writers."""
    recorder = TraceRecorder(tmp_path / "runs", run_id="run", clock=FixedClock())
    blocked = recorder.trace_path("s-bad")
    blocked.mkdir(parents=True)
    good = recorder.for_session("s-good")
    bad = recorder.for_session("s-bad")
    good.emit(_event())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TraceWriteWarning)
        bad.emit(_event())
        bad.emit(_event())
    assert bad.write_errors == 2
    assert good.write_errors == 0
    assert recorder.write_errors == 2
    recorder.close()


def test_parallel_sessions_match_sequential_output(tmp_path: Path) -> None:
    """NFR-6: eight concurrent sessions produce byte-identical files to sequential ones."""
    sessions = [f"session-{i}" for i in range(8)]
    events = [_event(step=i, text=f"message {i}") for i in range(5)]

    sequential = TraceRecorder(tmp_path / "seq", run_id="run", clock=FixedClock())
    for session_id in sessions:
        writer = sequential.for_session(session_id)
        for event in events:
            writer.emit(event)
    sequential.close()

    parallel = TraceRecorder(tmp_path / "par", run_id="run", clock=FixedClock())
    barrier = threading.Barrier(len(sessions))
    failures: list[BaseException] = []

    def run(session_id: str) -> None:
        try:
            writer = parallel.for_session(session_id)
            for event in events:
                barrier.wait(timeout=30)
                writer.emit(event)
        except BaseException as exc:  # pragma: no cover - reported below
            failures.append(exc)

    threads = [threading.Thread(target=run, args=(sid,)) for sid in sessions]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    parallel.close()

    assert not failures
    assert parallel.write_errors == 0
    for session_id in sessions:
        assert sequential.trace_path(session_id).read_bytes() == (
            parallel.trace_path(session_id).read_bytes()
        )
    assert sequential.write_errors == 0
