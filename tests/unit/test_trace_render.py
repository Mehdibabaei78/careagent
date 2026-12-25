"""Golden and CLI tests for trace list, show and stats rendering (T2.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from careagent.cli import app
from careagent.trace.events import TraceRecord, record_to_line
from careagent.trace.reader import list_sessions, read_records, summarize_session
from careagent.trace.render import compute_stats, render_list, render_show, render_stats

GOLDEN = Path(__file__).resolve().parents[1] / "golden"
TS = "2026-01-02T03:04:05.678Z"
RUN = "run-demo-1"
RUNNER = CliRunner()


def rec(
    type_: str,
    seq: int,
    step: int = 0,
    payload: dict[str, Any] | None = None,
    session_id: str = "sess-demo-1",
) -> TraceRecord:
    return TraceRecord.model_validate(
        {
            "v": 1,
            "ts": TS,
            "seq": seq,
            "run_id": RUN,
            "session_id": session_id,
            "step": step,
            "span_id": "a1",
            "parent_span_id": None,
            "type": type_,
            "payload": payload or {},
        }
    )


def records() -> list[TraceRecord]:
    return [
        rec(
            "session.started",
            0,
            payload={
                "prompt_version": "system-prompt-d1-v1",
                "domain": "airline",
                "model": "gpt-test",
                "react_mode": "single_call",
                "tool_choice": "required",
                "redacted": False,
            },
        ),
        rec(
            "observation.received",
            1,
            payload={
                "observation": "customer_said",
                "text": "Hi, I need to cancel reservation Q69X3R.",
            },
        ),
        rec(
            "llm.completed",
            2,
            payload={
                "stage": "react",
                "model": "gpt-test",
                "input_tokens": 120,
                "output_tokens": 30,
                "cached_tokens": 0,
                "cost_usd": 0.0012,
                "latency_ms": 850,
                "finish_reason": "tool_calls",
                "retries": 0,
                "content": "I will look up the customer first.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "get_user_details",
                        "arguments": {
                            "user_id": "raj_sanchez_7340",
                            "thought": "Identify the customer.",
                        },
                    }
                ],
            },
        ),
        rec(
            "react.thought",
            3,
            payload={"tool": "get_user_details", "thought": "Identify the customer."},
        ),
        rec(
            "action.proposed",
            4,
            payload={
                "call_id": "call_1",
                "tool": "get_user_details",
                "arguments": {
                    "user_id": "raj_sanchez_7340",
                    "thought": "Identify the customer.",
                },
            },
        ),
        rec(
            "guardrail.evaluated",
            5,
            payload={
                "stage": "action",
                "tool": "get_user_details",
                "verdict": {"type": "allow"},
            },
        ),
        rec(
            "action.emitted",
            6,
            payload={
                "call_id": "call_1",
                "tool": "get_user_details",
                "arguments": {"user_id": "raj_sanchez_7340"},
                "origin": "agent",
                "approval_id": None,
            },
        ),
        rec(
            "observation.received",
            7,
            step=1,
            payload={
                "observation": "tool_returned",
                "call_id": "call_1",
                "tool": "get_user_details",
                "content": '{"name":"Raj Sanchez"}',
                "is_error": False,
            },
        ),
        rec(
            "llm.completed",
            8,
            step=1,
            payload={
                "stage": "react",
                "model": "gpt-test",
                "input_tokens": 150,
                "output_tokens": 25,
                "cached_tokens": 10,
                "cost_usd": 0.002,
                "latency_ms": 600,
                "finish_reason": "tool_calls",
                "retries": 0,
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_2",
                        "name": "cancel_reservation",
                        "arguments": {
                            "reservation_id": "Q69X3R",
                            "thought": "Cancel the reservation.",
                        },
                    }
                ],
            },
        ),
        rec(
            "react.thought",
            9,
            step=1,
            payload={"tool": "cancel_reservation", "thought": "Cancel the reservation."},
        ),
        rec(
            "action.proposed",
            10,
            step=1,
            payload={
                "call_id": "call_2",
                "tool": "cancel_reservation",
                "arguments": {
                    "reservation_id": "Q69X3R",
                    "thought": "Cancel the reservation.",
                },
            },
        ),
        rec(
            "guardrail.evaluated",
            11,
            step=1,
            payload={
                "stage": "action",
                "tool": "cancel_reservation",
                "verdict": {
                    "type": "block",
                    "rule_id": "no-cancel-flown",
                    "reason": "The ticket has already been flown.",
                    "next": "explain",
                },
            },
        ),
        rec(
            "llm.completed",
            12,
            step=1,
            payload={
                "stage": "react",
                "model": "gpt-test",
                "input_tokens": 160,
                "output_tokens": 20,
                "cached_tokens": 0,
                "cost_usd": 0.0025,
                "latency_ms": 700,
                "finish_reason": "tool_calls",
                "retries": 1,
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_3",
                        "name": "respond_to_user",
                        "arguments": {
                            "message": "I'm sorry, but this reservation cannot be cancelled.",
                            "thought": "Explain the policy.",
                        },
                    }
                ],
            },
        ),
        rec(
            "react.thought",
            13,
            step=1,
            payload={"tool": "respond_to_user", "thought": "Explain the policy."},
        ),
        rec(
            "message.emitted",
            14,
            step=1,
            payload={
                "call_id": "call_3",
                "message": "I'm sorry, but this reservation cannot be cancelled.",
                "end_session": True,
            },
        ),
        rec(
            "session.ended",
            15,
            step=1,
            payload={"reason": "transfer"},
        ),
    ]


def second_session() -> list[TraceRecord]:
    return [
        rec(
            "session.started",
            0,
            payload={
                "prompt_version": "system-prompt-d1-v1",
                "domain": "airline",
                "model": "gpt-eval",
                "react_mode": "single_call",
                "tool_choice": "required",
                "redacted": False,
            },
            session_id="sess-demo-2",
        ),
        rec(
            "limit.reached",
            1,
            step=2,
            payload={
                "reason": "max_steps",
                "action": "transfer",
                "detail": "step budget exhausted",
            },
            session_id="sess-demo-2",
        ),
        rec(
            "error.raised",
            2,
            step=2,
            payload={"error_type": "LLMUnavailable", "detail": "no reply"},
            session_id="sess-demo-2",
        ),
        rec(
            "session.ended",
            3,
            step=2,
            payload={"reason": "error"},
            session_id="sess-demo-2",
        ),
    ]


def _golden(name: str) -> str:
    return (GOLDEN / name).read_text(encoding="utf-8")


def _write_demo(base: Path) -> tuple[Path, Path, Path]:
    runs_dir = base / "runs"
    traces = runs_dir / RUN / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for sid, items in (("sess-demo-1", records()), ("sess-demo-2", second_session())):
        path = traces / f"{sid}.jsonl"
        path.write_text("".join(record_to_line(item) + "\n" for item in items), encoding="utf-8")
        paths.append(path)
    return runs_dir, paths[0], paths[1]


def test_render_list_matches_golden(tmp_path: Path) -> None:
    """FR-O7: `trace list` rendering matches the golden file byte for byte."""
    runs_dir, _, _ = _write_demo(tmp_path)
    sessions = list_sessions(runs_dir)
    assert render_list(sessions) + "\n" == _golden("trace_render_list.txt")


def test_render_show_matches_golden(tmp_path: Path) -> None:
    """FR-O7: `trace show` renders the timeline and marks the blocked action."""
    runs_dir, first, _ = _write_demo(tmp_path)
    del runs_dir
    text = render_show(read_records(first), summary=summarize_session(first))
    assert text + "\n" == _golden("trace_render_show.txt")
    assert "BLOCKED" in text
    assert "rule=no-cancel-flown" in text


def test_render_stats_matches_golden(tmp_path: Path) -> None:
    """FR-O7: `trace stats` aggregates sessions into the golden summary."""
    runs_dir, _, _ = _write_demo(tmp_path)
    stats = compute_stats(list_sessions(runs_dir))
    assert render_stats(stats) + "\n" == _golden("trace_render_stats.txt")


def test_empty_renderers_return_placeholders() -> None:
    """FR-O7: rendering with no sessions or events gives stable placeholders."""
    assert render_list([]) == "No sessions recorded."
    assert render_show([]) == "No events recorded."
    text = render_stats(compute_stats([]))
    assert text.splitlines() == [
        "Sessions: 0",
        "Runs: 0",
        "Steps: 0",
        "Events: 0",
        "LLM calls: 0",
        "Tokens: 0 input, 0 output, 0 cached",
        "Cost: $0.000000",
        "Blocked actions: 0",
        "Errors: 0",
        "Limits reached: 0",
        "Models: -",
    ]


def test_trace_list_cli_matches_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-O7: `careagent trace list` prints the golden table, with optional run filter."""
    _write_demo(tmp_path)
    monkeypatch.chdir(tmp_path)
    golden = _golden("trace_render_list.txt")

    result = RUNNER.invoke(app, ["trace", "list"], prog_name="careagent")
    assert result.exit_code == 0, result.output
    assert result.stdout == golden

    filtered = RUNNER.invoke(app, ["trace", "list", "--run", RUN], prog_name="careagent")
    assert filtered.exit_code == 0
    assert filtered.stdout == golden

    missing = RUNNER.invoke(app, ["trace", "list", "--run", "unknown"], prog_name="careagent")
    assert missing.exit_code == 0
    assert missing.stdout == "No sessions recorded.\n"


def test_trace_list_cli_without_runs_directory_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-O7: listing before any run exists prints the empty placeholder."""
    monkeypatch.chdir(tmp_path)
    result = RUNNER.invoke(app, ["trace", "list"], prog_name="careagent")
    assert result.exit_code == 0
    assert result.stdout == "No sessions recorded.\n"

    stats = RUNNER.invoke(app, ["trace", "stats"], prog_name="careagent")
    assert stats.exit_code == 0
    assert stats.stdout == render_stats(compute_stats([])) + "\n"


def test_trace_show_cli_accepts_session_id_and_file_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-O7: `careagent trace show` resolves a session id or a trace file path."""
    _, first, _ = _write_demo(tmp_path)
    monkeypatch.chdir(tmp_path)
    golden = _golden("trace_render_show.txt")

    by_id = RUNNER.invoke(app, ["trace", "show", "sess-demo-1"], prog_name="careagent")
    assert by_id.exit_code == 0, by_id.output
    assert by_id.stdout == golden

    by_path = RUNNER.invoke(app, ["trace", "show", str(first)], prog_name="careagent")
    assert by_path.exit_code == 0, by_path.output
    assert by_path.stdout == golden


def test_trace_show_cli_fails_on_unknown_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-O7: an unknown session id fails with exit code 1 and a clear error."""
    _write_demo(tmp_path)
    monkeypatch.chdir(tmp_path)
    result = RUNNER.invoke(app, ["trace", "show", "nope"], prog_name="careagent")
    assert result.exit_code == 1
    assert "no trace file found for session 'nope'" in result.stderr


def test_trace_stats_cli_matches_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-O7: `careagent trace stats` prints the golden aggregate totals."""
    _write_demo(tmp_path)
    monkeypatch.chdir(tmp_path)

    result = RUNNER.invoke(app, ["trace", "stats"], prog_name="careagent")
    assert result.exit_code == 0, result.output
    assert result.stdout == _golden("trace_render_stats.txt")

    missing = RUNNER.invoke(app, ["trace", "stats", "--run", "unknown"], prog_name="careagent")
    assert missing.exit_code == 0
    assert missing.stdout == render_stats(compute_stats([])) + "\n"


def test_trace_replay_cli_reports_unreplayable_and_missing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-O8: `careagent trace replay` exits 1 with a clear message on failure."""
    _, first, _ = _write_demo(tmp_path)
    monkeypatch.chdir(tmp_path)

    unreplayable = RUNNER.invoke(app, ["trace", "replay", str(first)], prog_name="careagent")
    assert unreplayable.exit_code == 1
    assert "session.started has no serialized agent state" in unreplayable.stderr

    missing = RUNNER.invoke(
        app, ["trace", "replay", str(tmp_path / "missing.jsonl")], prog_name="careagent"
    )
    assert missing.exit_code == 1
    assert missing.stderr.strip() != ""
