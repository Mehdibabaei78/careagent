"""Tests for deterministic trace replay (T2.6)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tau2.data_model.message import ToolMessage, UserMessage
from typer.testing import CliRunner

from careagent.adapters.llm_fake import FakeLLM, call, say
from careagent.adapters.tau2 import CareAgentTau2Agent
from careagent.cli import app
from careagent.config import DomainConfig, ToolConfig, ToolKind
from careagent.core.models import Usage
from careagent.trace.events import TraceRecord, record_to_line
from careagent.trace.reader import read_records
from careagent.trace.replay import ReplayError, replay_trace
from careagent.trace.writer import TraceRecorder

POLICY = "POLICY:\n- Never cancel a flown ticket.\n- Confirm before refunds."
USER_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {"user_id": {"type": "string"}},
    "required": ["user_id"],
    "additionalProperties": False,
}
RUNNER = CliRunner()


class _FakeTool:
    """Minimal stand-in for a τ-bench environment tool."""

    def __init__(self, name: str, parameters: dict[str, Any] | None = None) -> None:
        self.name = name
        self.openai_schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": "A tool.",
                "parameters": parameters
                if parameters is not None
                else {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }


def _config(domain: str = "mock", **tools: ToolKind) -> DomainConfig:
    return DomainConfig(
        domain=domain,
        tools={name: ToolConfig(kind=kind) for name, kind in tools.items()},
    )


def _default_replies() -> list[Any]:
    usage = Usage(input_tokens=10, output_tokens=4, cost_usd=0.001)
    return [
        call(
            "get_user",
            {"user_id": "u1", "thought": "look up the user"},
            call_id="call_lookup",
            usage=usage,
        ),
        say("You are Ada.", usage=usage),
    ]


def _record_session(
    tmp_path: Path,
    replies: list[Any] | None = None,
    *,
    redact_pii: bool = False,
) -> tuple[Path, str, int]:
    """Run one two-step session against a materialised trace and return its file."""
    recorder = TraceRecorder(
        runs_dir=tmp_path / "runs",
        run_id="run-replay",
        redact_pii=redact_pii,
    )
    agent = CareAgentTau2Agent(
        [_FakeTool("get_user", parameters=USER_PARAMS)],
        POLICY,
        domain="mock",
        model="fake-model",
        llm=FakeLLM(replies if replies is not None else _default_replies()),
        domain_config=_config("mock", get_user=ToolKind.READ),
        trace=recorder,
    )
    state = agent.get_init_state()
    first, _ = agent.generate_next_message(UserMessage.text("Who am I?"), state)
    assert first.tool_calls is not None
    call_id = first.tool_calls[0].id
    tool_message = ToolMessage(
        id=call_id, role="tool", content='{"name":"Ada"}', requestor="assistant"
    )
    second, _ = agent.generate_next_message(tool_message, state)
    assert second.content == "You are Ada."
    session_id = state.agent_state.session_id
    steps = state.agent_state.step
    agent.close_open_sessions(reason="transfer")
    recorder.close()
    return recorder.trace_path(session_id), session_id, steps


def _rewrite(
    path: Path, edit: Callable[[list[TraceRecord]], list[TraceRecord]]
) -> list[TraceRecord]:
    records = edit(read_records(path))
    path.write_text("".join(record_to_line(record) + "\n" for record in records), encoding="utf-8")
    return records


def test_replay_reproduces_recorded_session(tmp_path: Path) -> None:
    """Replay rebuilds a recorded session and reproduces every emission (T2.6, FR-O8)."""
    path, session_id, steps = _record_session(tmp_path)
    report = replay_trace(path)
    assert report.session_id == session_id
    assert report.path == path
    assert report.steps == steps == 2
    assert report.prompt_version == "system-prompt-d1-v1"
    assert report.observations == 2
    assert report.emissions == 2
    assert replay_trace(path) == report


def test_replay_diverges_when_recorded_action_argument_changes(tmp_path: Path) -> None:
    """Replay fails at the first emission whose recorded arguments no longer match (T2.6, FR-O8)."""
    path, _, _ = _record_session(tmp_path)
    records = read_records(path)
    action_seq = next(
        record.seq
        for record in records
        if record.type == "action.emitted" and record.payload.get("tool") == "get_user"
    )

    def edit(items: list[TraceRecord]) -> list[TraceRecord]:
        edited: list[TraceRecord] = []
        changed = False
        for record in items:
            if not changed and record.type == "llm.completed" and record.payload.get("tool_calls"):
                payload = dict(record.payload)
                raw_calls = [dict(item) for item in payload["tool_calls"]]
                arguments = json.loads(raw_calls[0]["arguments"])
                arguments["user_id"] = "u2"
                raw_calls[0]["arguments"] = json.dumps(arguments, sort_keys=True)
                payload["tool_calls"] = raw_calls
                record = record.model_copy(update={"payload": payload})
                changed = True
            edited.append(record)
        assert changed
        return edited

    _rewrite(path, edit)
    with pytest.raises(ReplayError) as excinfo:
        replay_trace(path)
    message = str(excinfo.value)
    assert message.startswith(f"step 1: replay diverged at seq {action_seq}: ")
    assert "expected action 'get_user'" in message
    assert '"user_id":"u1"' in message
    assert '"user_id":"u2"' in message


def test_replay_diverges_when_recorded_reply_text_changes(tmp_path: Path) -> None:
    """Replay fails when the model reply recorded for a step was edited (T2.6, FR-O8)."""
    path, _, _ = _record_session(tmp_path)
    records = read_records(path)
    message_seq = next(record.seq for record in records if record.type == "message.emitted")

    def edit(items: list[TraceRecord]) -> list[TraceRecord]:
        edited: list[TraceRecord] = []
        changed = False
        for record in items:
            if (
                not changed
                and record.type == "llm.completed"
                and record.payload.get("content") == "You are Ada."
            ):
                payload = dict(record.payload)
                payload["content"] = "You are Bob."
                record = record.model_copy(update={"payload": payload})
                changed = True
            edited.append(record)
        assert changed
        return edited

    _rewrite(path, edit)
    with pytest.raises(ReplayError) as excinfo:
        replay_trace(path)
    message = str(excinfo.value)
    assert message.startswith(f"step 2: replay diverged at seq {message_seq}:")
    assert "expected message" in message
    assert "You are Ada." in message
    assert "You are Bob." in message


def test_replay_rejects_redacted_trace(tmp_path: Path) -> None:
    """Replay refuses redacted traces or traces without a redaction flag (T2.6, FR-O8)."""
    path, session_id, _ = _record_session(tmp_path / "redacted", redact_pii=True)
    with pytest.raises(ReplayError) as excinfo:
        replay_trace(path)
    message = str(excinfo.value)
    assert message.startswith(f"{session_id}: ")
    assert "cannot replay this trace because it is redacted" in message
    assert "trace.redact_pii=false" in message

    other, _, _ = _record_session(tmp_path / "unredacted")

    def strip_flag(items: list[TraceRecord]) -> list[TraceRecord]:
        stripped: list[TraceRecord] = []
        for record in items:
            if record.type == "session.started":
                payload = {key: value for key, value in record.payload.items() if key != "redacted"}
                record = record.model_copy(update={"payload": payload})
            stripped.append(record)
        return stripped

    _rewrite(other, strip_flag)
    with pytest.raises(ReplayError) as missing:
        replay_trace(other)
    assert "cannot replay this trace because it is redacted" in str(missing.value)


def test_replay_rejects_hitl_empty_and_missing_started(tmp_path: Path) -> None:
    """Replay rejects empty traces, traces without a start, and HITL traces (T2.6, FR-O8)."""
    path, _, _ = _record_session(tmp_path)
    original = path.read_text(encoding="utf-8")

    path.write_text("", encoding="utf-8")
    with pytest.raises(ReplayError) as empty:
        replay_trace(path)
    assert "trace file is empty" in str(empty.value)

    path.write_text(original, encoding="utf-8")
    _rewrite(path, lambda items: [item for item in items if item.type != "session.started"])
    with pytest.raises(ReplayError) as missing:
        replay_trace(path)
    assert "trace has no session.started event; cannot rebuild the session" in str(missing.value)

    path.write_text(original, encoding="utf-8")
    existing = read_records(path)
    approval_seq = max(item.seq for item in existing) + 1

    def add_approval(items: list[TraceRecord]) -> list[TraceRecord]:
        last = items[-1]
        approval = last.model_copy(
            update={
                "seq": approval_seq,
                "type": "approval.requested",
                "payload": {"approval_id": "apr_1", "tool": "get_user"},
            }
        )
        return [*items, approval]

    _rewrite(path, add_approval)
    with pytest.raises(ReplayError) as hitl:
        replay_trace(path)
    expected = (
        f"HITL replay is not supported (trace contains approval.requested at seq {approval_seq})"
    )
    assert expected in str(hitl.value)


def test_replay_rejects_missing_state_prompts_and_prompt_mismatch(tmp_path: Path) -> None:
    """Replay validates the serialized state, prompts and prompt version (T2.6, FR-O8)."""
    path, _, _ = _record_session(tmp_path)
    original = path.read_text(encoding="utf-8")

    def drop(key: str) -> Callable[[list[TraceRecord]], list[TraceRecord]]:
        def edit(items: list[TraceRecord]) -> list[TraceRecord]:
            edited: list[TraceRecord] = []
            for record in items:
                if record.type == "session.started":
                    payload = {name: value for name, value in record.payload.items() if name != key}
                    record = record.model_copy(update={"payload": payload})
                edited.append(record)
            return edited

        return edit

    path.write_text(original, encoding="utf-8")
    _rewrite(path, drop("state"))
    with pytest.raises(ReplayError) as no_state:
        replay_trace(path)
    assert "session.started has no serialized agent state" in str(no_state.value)

    path.write_text(original, encoding="utf-8")
    _rewrite(path, drop("prompts"))
    with pytest.raises(ReplayError) as no_prompts:
        replay_trace(path)
    assert "session.started has no prompts record" in str(no_prompts.value)

    path.write_text(original, encoding="utf-8")

    def rename_version(items: list[TraceRecord]) -> list[TraceRecord]:
        edited: list[TraceRecord] = []
        for record in items:
            if record.type == "session.started":
                payload = dict(record.payload)
                payload["prompt_version"] = "other"
                record = record.model_copy(update={"payload": payload})
            edited.append(record)
        return edited

    _rewrite(path, rename_version)
    with pytest.raises(ReplayError) as mismatch:
        replay_trace(path)
    assert "prompt version mismatch: trace recorded 'other'" in str(mismatch.value)


def test_replay_rejects_wrong_first_observation(tmp_path: Path) -> None:
    """Replay requires the first recorded observation to be the customer's message (T2.6, FR-O8)."""
    path, session_id, _ = _record_session(tmp_path)

    def swap_observation(items: list[TraceRecord]) -> list[TraceRecord]:
        swapped = False
        edited: list[TraceRecord] = []
        for record in items:
            if not swapped and record.type == "observation.received":
                record = record.model_copy(
                    update={
                        "payload": {
                            "observation": "tool_returned",
                            "call_id": "call_lookup",
                            "tool": "get_user",
                            "content": "{}",
                            "is_error": False,
                        }
                    }
                )
                swapped = True
            edited.append(record)
        assert swapped
        return edited

    _rewrite(path, swap_observation)
    with pytest.raises(ReplayError) as excinfo:
        replay_trace(path)
    message = str(excinfo.value)
    assert message.startswith(f"{session_id}: replay must start with a customer_said observation, ")
    assert "got 'tool_returned' at seq" in message


def test_trace_replay_cli_prints_report(tmp_path: Path) -> None:
    """The trace replay CLI prints the replay report and exits 1 on divergence (T2.6, FR-O8)."""
    path, session_id, _ = _record_session(tmp_path)
    report = replay_trace(path)
    result = RUNNER.invoke(app, ["trace", "replay", str(path)], prog_name="careagent")
    assert result.exit_code == 0, result.stderr
    assert result.stdout == (
        f"replay OK: session {session_id}, {report.steps} steps, "
        f"{report.emissions} emitted actions matched\n"
    )

    def change_arguments(items: list[TraceRecord]) -> list[TraceRecord]:
        changed = False
        edited: list[TraceRecord] = []
        for record in items:
            if not changed and record.type == "llm.completed" and record.payload.get("tool_calls"):
                payload = dict(record.payload)
                raw_calls = [dict(item) for item in payload["tool_calls"]]
                arguments = json.loads(raw_calls[0]["arguments"])
                arguments["user_id"] = "u2"
                raw_calls[0]["arguments"] = json.dumps(arguments, sort_keys=True)
                payload["tool_calls"] = raw_calls
                record = record.model_copy(update={"payload": payload})
                changed = True
            edited.append(record)
        assert changed
        return edited

    _rewrite(path, change_arguments)
    failed = RUNNER.invoke(app, ["trace", "replay", str(path)], prog_name="careagent")
    assert failed.exit_code == 1
    assert "replay diverged" in failed.stderr
