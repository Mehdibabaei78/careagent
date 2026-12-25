"""Unit tests for trace reading, usage aggregation and the results join (T2.3)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from careagent.trace.events import TraceRecord, record_to_line
from careagent.trace.reader import (
    StepUsage,
    find_session_file,
    index_sessions,
    iter_records,
    join_results,
    list_sessions,
    parse_record,
    read_records,
    resolve_trace_target,
    summarize_session,
    usage_for_step,
)

TS = "2026-01-02T03:04:05.678Z"


def _rec(
    type_: str,
    *,
    seq: int = 0,
    step: int = 0,
    run_id: str = "run-1",
    session_id: str = "s1",
    payload: dict[str, Any] | None = None,
) -> TraceRecord:
    return TraceRecord.model_validate(
        {
            "v": 1,
            "ts": TS,
            "seq": seq,
            "run_id": run_id,
            "session_id": session_id,
            "step": step,
            "span_id": "a1",
            "parent_span_id": None,
            "type": type_,
            "payload": payload or {},
        }
    )


def _write(path: Path, records: list[TraceRecord]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(record_to_line(record) + "\n" for record in records)
    path.write_text(text, encoding="utf-8")
    return path


def test_usage_for_step_sums_only_llm_completed_events_of_that_step() -> None:
    """FR-O3: usage and cost of a step aggregate every llm.completed event in that step."""
    records = [
        _rec(
            "llm.completed",
            step=1,
            seq=0,
            payload={
                "input_tokens": 100,
                "output_tokens": 20,
                "cached_tokens": 10,
                "cost_usd": 0.25,
            },
        ),
        _rec("action.emitted", step=1, seq=1, payload={"tool": "get_user", "input_tokens": 999}),
        _rec(
            "llm.completed",
            step=1,
            seq=2,
            payload={"input_tokens": 50, "output_tokens": 5, "cost_usd": 0.5},
        ),
        _rec(
            "llm.completed",
            step=2,
            seq=3,
            payload={"input_tokens": 7, "output_tokens": 8, "cost_usd": 1.0},
        ),
    ]
    usage = usage_for_step(records, 1)
    assert usage == StepUsage(
        llm_calls=2,
        input_tokens=150,
        output_tokens=25,
        cached_tokens=10,
        cost_usd=pytest.approx(0.75),
    )
    assert usage_for_step(records, 2).llm_calls == 1
    assert usage_for_step(records, 2).cost_usd == pytest.approx(1.0)


def test_usage_for_step_for_unknown_step_is_zero() -> None:
    """FR-O3: a step with no model calls reports zeros and zero cost."""
    records = [
        _rec(
            "llm.completed",
            step=0,
            payload={"input_tokens": 4, "output_tokens": 2, "cost_usd": 0.1},
        )
    ]
    assert usage_for_step(records, 5) == StepUsage(
        llm_calls=0, input_tokens=0, output_tokens=0, cached_tokens=0, cost_usd=0.0
    )
    assert usage_for_step([], 0) == StepUsage()


def test_usage_cost_is_unknown_when_any_call_cost_is_missing_or_invalid() -> None:
    """FR-O3: an unknown cost is None, never zero, and poisons the whole step total."""
    known = _rec("llm.completed", step=0, seq=0, payload={"input_tokens": 1, "cost_usd": 0.2})
    missing = _rec("llm.completed", step=0, seq=1, payload={"input_tokens": 2})
    null_cost = _rec("llm.completed", step=0, seq=2, payload={"input_tokens": 2, "cost_usd": None})
    bool_cost = _rec("llm.completed", step=0, seq=3, payload={"input_tokens": 2, "cost_usd": True})
    str_cost = _rec("llm.completed", step=0, seq=4, payload={"input_tokens": 2, "cost_usd": "0.3"})
    for bad in (missing, null_cost, bool_cost, str_cost):
        usage = usage_for_step([known, bad], 0)
        assert usage.llm_calls == 2
        assert usage.input_tokens == 3
        assert usage.cost_usd is None
    assert usage_for_step([null_cost, known], 0).cost_usd is None


def test_usage_tokens_ignore_non_integer_or_boolean_values() -> None:
    """FR-O3: malformed token fields count as zero instead of crashing aggregation."""
    records = [
        _rec(
            "llm.completed",
            step=0,
            seq=0,
            payload={"input_tokens": True, "output_tokens": "12", "cached_tokens": None},
        ),
        _rec(
            "llm.completed",
            step=0,
            seq=1,
            payload={"input_tokens": 5, "output_tokens": 6, "cached_tokens": 1},
        ),
    ]
    usage = usage_for_step(records, 0)
    assert (usage.input_tokens, usage.output_tokens, usage.cached_tokens) == (5, 6, 1)


def test_iter_records_skips_blank_lines_and_rejects_corrupt_lines(tmp_path: Path) -> None:
    """FR-O3: trace files tolerate blank lines but report the path and line on corruption."""
    path = _write(
        tmp_path / "ok.jsonl",
        [
            _rec("session.started", seq=0, payload={"prompt_version": "v1"}),
            _rec("session.ended", seq=1),
        ],
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n   \n")
    assert [r.type for r in iter_records(path)] == ["session.started", "session.ended"]
    assert len(read_records(path)) == 2

    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        record_to_line(_rec("session.started", seq=0))
        + "\n"
        + "{not json\n"
        + record_to_line(_rec("session.ended", seq=1))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as caught:
        read_records(bad)
    message = str(caught.value)
    assert str(bad) in message
    assert "line 2" in message
    assert "not a valid trace record" in message
    assert parse_record(record_to_line(_rec("session.ended", seq=1))).seq == 1


def test_summarize_session_reads_started_payload_and_counts(tmp_path: Path) -> None:
    """FR-O3: a session summary reports events, last step, last timestamp, model and prompt."""
    path = _write(
        tmp_path / "runs" / "run-9" / "traces" / "s1.jsonl",
        [
            _rec(
                "session.started",
                seq=0,
                step=0,
                run_id="run-9",
                payload={"prompt_version": "system-prompt-d1-v1", "model": "gpt-x"},
            ),
            _rec("llm.completed", seq=1, step=1, run_id="run-9", payload={"input_tokens": 1}),
            _rec("message.emitted", seq=2, step=3, run_id="run-9", payload={"message": "hi"}),
        ],
    )
    summary = summarize_session(path)
    assert summary.run_id == "run-9"
    assert summary.session_id == "s1"
    assert summary.path == path
    assert summary.events == 3
    assert summary.steps == 3
    assert summary.last_ts == TS
    assert summary.prompt_version == "system-prompt-d1-v1"
    assert summary.model == "gpt-x"


def test_summarize_session_tolerates_missing_or_bad_started_fields(tmp_path: Path) -> None:
    """FR-O3: a trace without session.started or with non-string fields still summarizes."""
    no_started = _write(
        tmp_path / "a.jsonl",
        [_rec("llm.completed", seq=0, step=2, session_id="s2", payload={})],
    )
    summary = summarize_session(no_started)
    assert summary.session_id == "s2"
    assert summary.prompt_version is None
    assert summary.model is None
    assert summary.steps == 2

    bad_started = _write(
        tmp_path / "b.jsonl",
        [
            _rec(
                "session.started",
                seq=0,
                payload={"prompt_version": 3, "model": None},
            )
        ],
    )
    bad = summarize_session(bad_started)
    assert bad.prompt_version is None
    assert bad.model is None
    assert bad.events == 1


def test_summarize_session_rejects_empty_file(tmp_path: Path) -> None:
    """FR-O3: an empty trace file is an explicit error, not an empty summary."""
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        summarize_session(empty)
    assert str(empty) in str(caught.value)
    assert "trace file is empty" in str(caught.value)


def test_list_sessions_is_sorted_and_can_filter_by_run(tmp_path: Path) -> None:
    """FR-O3: trace list walks every run, sorted by run then session, or just one run."""
    runs = tmp_path / "runs"
    _write(
        runs / "run-b" / "traces" / "s2.jsonl",
        [_rec("session.ended", run_id="run-b", session_id="s2")],
    )
    _write(
        runs / "run-a" / "traces" / "z.jsonl",
        [_rec("session.ended", run_id="run-a", session_id="z")],
    )
    _write(
        runs / "run-a" / "traces" / "a.jsonl",
        [_rec("session.ended", run_id="run-a", session_id="a")],
    )
    _write(
        runs / "run-c" / "traces" / "s3.jsonl",
        [_rec("session.ended", run_id="run-c", session_id="s3", step=4)],
    )
    all_sessions = list_sessions(runs)
    assert [(s.run_id, s.session_id) for s in all_sessions] == [
        ("run-a", "a"),
        ("run-a", "z"),
        ("run-b", "s2"),
        ("run-c", "s3"),
    ]
    only_a = list_sessions(runs, run="run-a")
    assert [(s.run_id, s.session_id) for s in only_a] == [("run-a", "a"), ("run-a", "z")]
    assert list_sessions(runs, run="missing") == []
    assert list_sessions(tmp_path / "nowhere") == []


def test_find_session_file_matches_session_id_inside_file(tmp_path: Path) -> None:
    """FR-O5: a session id resolves to its trace file even when the filename is hashed."""
    runs = tmp_path / "runs"
    target = _write(
        runs / "run-1" / "traces" / "hashed-name.jsonl",
        [_rec("session.started", session_id="[a]|b")],
    )
    _write(runs / "run-1" / "traces" / "other.jsonl", [_rec("session.started", session_id="s1")])
    (runs / "run-1" / "traces" / "broken.jsonl").write_text("{oops\n", encoding="utf-8")
    (runs / "run-1" / "traces" / "empty.jsonl").write_text("\n", encoding="utf-8")

    assert find_session_file("[a]|b", runs) == target
    assert find_session_file("s1", runs).name == "other.jsonl"
    with pytest.raises(FileNotFoundError) as caught:
        find_session_file("ghost", runs)
    assert "no trace file found for session 'ghost'" in str(caught.value)
    assert str(runs) in str(caught.value)


def test_resolve_trace_target_accepts_file_or_session_id(tmp_path: Path) -> None:
    """FR-O5: the CLI target may be an existing trace file or a session id."""
    runs = tmp_path / "runs"
    trace_file = _write(
        runs / "run-1" / "traces" / "s1.jsonl",
        [_rec("session.started", session_id="s1")],
    )
    loose = tmp_path / "loose.jsonl"
    loose.write_text("", encoding="utf-8")
    assert resolve_trace_target(str(loose), runs) == loose
    assert resolve_trace_target("s1", runs) == trace_file
    with pytest.raises(FileNotFoundError):
        resolve_trace_target("nope", runs)


def test_index_sessions_maps_ids_and_skips_unreadable_files(tmp_path: Path) -> None:
    """FR-O5: the session index opens only the first line and ignores empty or corrupt files."""
    runs = tmp_path / "runs"
    first = _write(
        runs / "run-1" / "traces" / "a.jsonl",
        [_rec("session.started", session_id="s1")],
    )
    duplicate = _write(
        runs / "run-1" / "traces" / "b.jsonl",
        [_rec("session.started", session_id="s1")],
    )
    _write(runs / "run-1" / "traces" / "c.jsonl", [_rec("session.started", session_id="s2")])
    (runs / "run-1" / "traces" / "bad.jsonl").write_text("{oops\n", encoding="utf-8")
    (runs / "run-1" / "traces" / "empty.jsonl").write_text("", encoding="utf-8")
    index = index_sessions(runs)
    assert set(index) == {"s1", "s2"}
    assert index["s2"].name == "c.jsonl"
    assert index["s1"] in (first, duplicate)


def _join_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    runs = tmp_path / "runs"
    _write(
        runs / "run-1" / "traces" / "s1.jsonl",
        [
            _rec(
                "llm.completed",
                seq=0,
                step=0,
                payload={
                    "input_tokens": 3,
                    "output_tokens": 4,
                    "cached_tokens": 1,
                    "cost_usd": 0.1,
                },
            ),
            _rec(
                "llm.completed",
                seq=1,
                step=0,
                payload={"input_tokens": 5, "output_tokens": 6, "cost_usd": 0.2},
            ),
            _rec("action.emitted", seq=2, step=0, payload={"tool": "get_user", "arguments": {}}),
            _rec("message.emitted", seq=3, step=1, payload={"message": "hi", "end_session": False}),
            _rec("llm.completed", seq=4, step=1, payload={"input_tokens": 2, "output_tokens": 1}),
            _rec(
                "llm.completed",
                seq=5,
                step=2,
                payload={"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.5},
            ),
        ],
    )
    _write(
        runs / "run-1" / "traces" / "sbad.jsonl",
        [_rec("session.started", session_id="sbad")],
    )
    with (runs / "run-1" / "traces" / "sbad.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{truncated\n")

    def marker(session_id: Any, step: Any) -> dict[str, Any]:
        return {
            "role": "assistant",
            "raw_data": {"careagent": {"session_id": session_id, "step": step}},
        }

    results: dict[str, Any] = {
        "simulations": [
            {
                "id": "sim-1",
                "task_id": "1",
                "trial": 2,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "raw_data": {"careagent": {"session_id": "s1", "step": 1}},
                        "usage": {"input_tokens": 10, "output_tokens": "5", "extra": True},
                        "cost": 0.25,
                    },
                    marker("s1", 0),
                    marker("missing", 0),
                    marker("s1", 2),
                    marker("s1", True),
                    marker(3, 0),
                    {"role": "assistant", "raw_data": {"other": 1}},
                    {"role": "assistant", "raw_data": "not-a-mapping"},
                    {"role": "assistant", "raw_data": {"careagent": "not-a-mapping"}},
                    {
                        "role": "assistant",
                        "raw_data": {"careagent": {"session_id": "sbad", "step": 0}},
                        "cost": True,
                    },
                    {"role": "tool", "content": "{}"},
                ],
            },
            {
                "task_id": "2",
                "messages": [marker("s1", 0)],
            },
            "not-a-sim",
            {"task_id": "3", "messages": "bad"},
        ]
    }
    return runs, results


def test_join_results_links_assistant_markers_to_trace_steps(tmp_path: Path) -> None:
    """FR-O5: raw_data.careagent joins assistant messages to their trace step and emission."""
    runs, results = _join_fixture(tmp_path)
    joined = join_results(results, runs_dir=runs)
    assert len(joined) == 6

    first = joined[0]
    assert (first.simulation_index, first.simulation_id, first.task_id) == (0, "sim-1", "1")
    assert first.trial == 2
    assert first.message_index == 1
    assert (first.session_id, first.step) == ("s1", 1)
    assert first.trace_path == runs / "run-1" / "traces" / "s1.jsonl"
    assert first.emitted_type == "message.emitted"
    assert first.emitted_tool == "respond_to_user"
    assert first.trace_usage == StepUsage(
        llm_calls=1, input_tokens=2, output_tokens=1, cached_tokens=0, cost_usd=None
    )
    assert first.reported_usage == {"input_tokens": 10, "output_tokens": 0, "extra": 0}
    assert first.reported_cost == 0.25

    action = joined[1]
    assert action.message_index == 2
    assert action.emitted_type == "action.emitted"
    assert action.emitted_tool == "get_user"
    assert action.trace_usage is not None
    assert action.trace_usage.llm_calls == 2
    assert (action.trace_usage.input_tokens, action.trace_usage.output_tokens) == (8, 10)
    assert action.trace_usage.cached_tokens == 1
    assert action.trace_usage.cost_usd == pytest.approx(0.3)
    assert action.reported_usage is None
    assert action.reported_cost is None


def test_join_results_keeps_unlinked_and_invalid_cost_messages(tmp_path: Path) -> None:
    """FR-O3: a missing trace leaves the join entry with None fields instead of failing."""
    runs, results = _join_fixture(tmp_path)
    joined = join_results(results, runs_dir=runs)

    missing = joined[2]
    assert missing.session_id == "missing"
    assert missing.trace_path is None
    assert missing.emitted_type is None
    assert missing.emitted_tool is None
    assert missing.trace_usage is None
    assert missing.reported_usage is None
    assert missing.reported_cost is None

    step_two = joined[3]
    assert step_two.step == 2
    assert step_two.emitted_type is None
    assert step_two.emitted_tool is None
    assert step_two.trace_usage == StepUsage(
        llm_calls=1, input_tokens=1, output_tokens=1, cached_tokens=0, cost_usd=0.5
    )

    corrupt = joined[4]
    assert corrupt.session_id == "sbad"
    assert corrupt.trace_path == runs / "run-1" / "traces" / "sbad.jsonl"
    assert corrupt.emitted_type is None
    assert corrupt.trace_usage == StepUsage(
        llm_calls=0, input_tokens=0, output_tokens=0, cached_tokens=0, cost_usd=0.0
    )
    assert corrupt.reported_cost is None

    defaulted = joined[5]
    assert defaulted.simulation_index == 1
    assert defaulted.simulation_id is None
    assert defaulted.task_id == "2"
    assert defaulted.trial == 0
    assert defaulted.message_index == 0
    assert defaulted.emitted_tool == "get_user"


def test_join_results_reads_results_file_and_directory(tmp_path: Path) -> None:
    """FR-O5: results can be given as a mapping, a results.json path or its directory."""
    runs, results = _join_fixture(tmp_path)
    results_file = tmp_path / "results.json"
    results_file.write_text(json.dumps(results), encoding="utf-8")
    from_mapping = join_results(results, runs_dir=runs)
    from_file = join_results(results_file, runs_dir=runs)
    from_dir = join_results(tmp_path, runs_dir=runs)
    assert from_file == from_mapping
    assert from_dir == from_mapping


def test_join_results_handles_absent_simulations_and_bad_results(tmp_path: Path) -> None:
    """FR-O5: results without a simulations list join to nothing; non-object JSON is an error."""
    assert join_results({}, runs_dir=tmp_path) == []
    assert join_results({"simulations": "nope"}, runs_dir=tmp_path) == []
    assert join_results({"simulations": [{"messages": []}]}, runs_dir=tmp_path) == []

    bad = tmp_path / "results.json"
    bad.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        join_results(bad, runs_dir=tmp_path)
    assert "results file must contain a JSON object" in str(caught.value)


def test_trace_modules_do_not_import_tau2_or_cli_frameworks() -> None:
    """FR-O5: the trace package is environment-agnostic and never imports tau2 or typer."""
    code = (
        "import sys\n"
        "import careagent.trace\n"
        "import careagent.trace.events, careagent.trace.redact, careagent.trace.writer\n"
        "import careagent.trace.reader, careagent.trace.render, careagent.trace.replay\n"
        "import careagent.trace.otel\n"
        "forbidden = ('tau2', 'litellm', 'fastapi', 'typer')\n"
        "found = sorted({\n"
        "    name.split('.')[0]\n"
        "    for name in sys.modules\n"
        "    if name.split('.')[0] in forbidden\n"
        "})\n"
        "if found:\n"
        "    print('forbidden imports:', ','.join(found))\n"
        "    raise SystemExit(1)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
