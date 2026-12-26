"""Unit tests for the ReAct machine in ``careagent.core.machine``."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import pytest

from careagent.adapters.llm_fake import FakeLLM, call, say
from careagent.core.errors import LLMUnavailable
from careagent.core.history import (
    FEEDBACK_PREFIX,
    HistoryInvariantError,
    check_history,
    wrap_customer,
    wrap_tool_result,
)
from careagent.core.machine import (
    FALLBACK_MESSAGE,
    ReActMachine,
    action_hash,
    validate_arguments,
)
from careagent.core.models import (
    AgentState,
    Allow,
    ApprovalDecided,
    ApprovalDecision,
    ApprovalPending,
    ApprovalRequest,
    ApprovalShadowed,
    AssistantMessageItem,
    AwaitApproval,
    Block,
    CallTool,
    ConfirmationState,
    Counters,
    CustomerSaid,
    EvidenceCall,
    FactStoreData,
    Fail,
    FeedbackItem,
    LLMReply,
    NeedEvidence,
    Phase,
    RawToolCall,
    Respond,
    ToolCallProposal,
    ToolKind,
    ToolResultItem,
    ToolReturned,
    ToolSpec,
    Usage,
    UserMessageItem,
    canonical_json,
)
from careagent.core.ports import (
    AllowAllGuard,
    AllowAllOutputGuard,
    NoApprovalPolicy,
    NullTrace,
)
from careagent.core.prompts import (
    ACT_INSTRUCTION,
    RESPOND_TOOL_NAME,
    THINK_INSTRUCTION,
    TRANSFER_MESSAGE,
    PromptSet,
)

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
POLICY = "POLICY:\n- Never cancel a flown ticket.\n- Confirm before refunds."


class FixedClock:
    """A clock that always returns the same instant."""

    def __init__(self, now: datetime = NOW) -> None:
        self._now = now

    def now(self) -> datetime:
        return self._now


ScriptedVerdict = Any


class ScriptedGuard:
    """Action guard that plays scripted verdicts, exceptions or callables."""

    def __init__(self, *verdicts: ScriptedVerdict) -> None:
        self._queue: deque[ScriptedVerdict] = deque(verdicts)
        self.proposals: list[tuple[ToolCallProposal, AgentState]] = []

    def evaluate(self, proposal: ToolCallProposal, state: AgentState) -> Any:
        self.proposals.append((proposal, state))
        if not self._queue:
            raise AssertionError("ScriptedGuard received an unexpected extra evaluation")
        item = self._queue.popleft()
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(proposal, state)
        return item


class ScriptedOutputGuard:
    """Output guard that plays scripted verdicts, exceptions or callables."""

    def __init__(self, *verdicts: ScriptedVerdict) -> None:
        self._queue: deque[ScriptedVerdict] = deque(verdicts)
        self.messages: list[str] = []

    def evaluate(self, message: str, state: AgentState) -> Any:
        del state
        self.messages.append(message)
        if not self._queue:
            raise AssertionError("ScriptedOutputGuard received an unexpected extra evaluation")
        item = self._queue.popleft()
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(message)
        return item


class RecordingApprovals:
    """Approval transport that records requests/consumes and plays scripted outcomes."""

    def __init__(
        self,
        *outcomes: Any,
        request_error: Exception | None = None,
        consume_error: Exception | None = None,
    ) -> None:
        self._outcomes: deque[Any] = deque(outcomes)
        self.request_error = request_error
        self.consume_error = consume_error
        self.requests: list[ApprovalRequest] = []
        self.consumed: list[tuple[str, str]] = []

    def request(self, req: ApprovalRequest) -> Any:
        self.requests.append(req)
        if self.request_error is not None:
            raise self.request_error
        if not self._outcomes:
            return ApprovalPending(approval_id=req.approval_id)
        item = self._outcomes.popleft()
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(req)
        return item

    def consume(self, approval_id: str, action_hash_value: str) -> None:
        self.consumed.append((approval_id, action_hash_value))
        if self.consume_error is not None:
            raise self.consume_error


class ScriptedPolicy:
    """Approval policy returning a scripted boolean or raising a scripted exception."""

    def __init__(self, needed: bool = False, *, error: Exception | None = None) -> None:
        self.needed = needed
        self.error = error
        self.calls: list[ToolCallProposal] = []

    def required(self, proposal: ToolCallProposal, state: AgentState) -> bool:
        del state
        self.calls.append(proposal)
        if self.error is not None:
            raise self.error
        return self.needed


GET_USER = ToolSpec(
    name="get_user",
    description="Read a user profile.",
    parameters={
        "type": "object",
        "properties": {
            "user_id": {"type": "string"},
            "fields": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["user_id"],
        "additionalProperties": False,
    },
    kind=ToolKind.READ,
)
UPDATE_USER = ToolSpec(
    name="update_user",
    description="Update a user profile.",
    parameters={
        "type": "object",
        "properties": {
            "user_id": {"type": "string"},
            "name": {"type": "string"},
        },
        "required": ["user_id"],
        "additionalProperties": False,
    },
    kind=ToolKind.WRITE,
)
TRANSFER = ToolSpec(
    name="transfer_to_human_agents",
    description="Transfer the customer to a human agent.",
    parameters={
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": False,
    },
    kind=ToolKind.TRANSFER,
)


def _prompts() -> PromptSet:
    return PromptSet(policy=POLICY, tools=[GET_USER, UPDATE_USER, TRANSFER])


def _state(
    *,
    session_id: str = "s1",
    domain: str = "mock",
    phase: Phase = Phase.RUNNING,
    step: int = 0,
    history: list[Any] | None = None,
    counters: Counters | None = None,
    usage: Usage | None = None,
    pending: ToolCallProposal | None = None,
    pending_approval_id: str | None = None,
) -> AgentState:
    return AgentState(
        session_id=session_id,
        domain=domain,
        phase=phase,
        step=step,
        history=list(history or []),
        facts=FactStoreData(),
        pending=pending,
        pending_approval_id=pending_approval_id,
        confirmation=ConfirmationState(),
        counters=counters or Counters(),
        usage=usage or Usage(),
    )


def _build(
    replies: Iterable[Any] = (),
    *,
    guard: Any = None,
    output_guard: Any = None,
    approvals: Any = None,
    approval_policy: Any = None,
    react_mode: Literal["single_call", "two_call"] = "single_call",
    llm_args: Mapping[str, Any] | None = None,
    tool_choice: str = "required",
    internal_iterations: int = 6,
    env_errors_before_transfer: int = 8,
    approval_timeout_seconds: int = 900,
) -> tuple[ReActMachine, FakeLLM, NullTrace, PromptSet]:
    prompts = _prompts()
    llm = FakeLLM(list(replies))
    trace = NullTrace()
    machine = ReActMachine(
        prompts=prompts,
        llm=llm,
        guard=guard if guard is not None else AllowAllGuard(),
        output_guard=output_guard if output_guard is not None else AllowAllOutputGuard(),
        approvals=approvals if approvals is not None else RecordingApprovals(),
        approval_policy=approval_policy if approval_policy is not None else NoApprovalPolicy(),
        trace=trace,
        clock=FixedClock(),
        model="test-model",
        react_mode=react_mode,
        llm_args=llm_args,
        tool_choice=tool_choice,
        internal_iterations=internal_iterations,
        env_errors_before_transfer=env_errors_before_transfer,
        approval_timeout_seconds=approval_timeout_seconds,
    )
    return machine, llm, trace, prompts


def _types(trace: NullTrace) -> list[str]:
    return [event.type for event in trace.events]


def _events(trace: NullTrace, event_type: str) -> list[Any]:
    return [event for event in trace.events if event.type == event_type]


# ---------------------------------------------------------------------------
# validate_arguments / action_hash
# ---------------------------------------------------------------------------


def test_validate_arguments_checks_required_and_additional_properties() -> None:
    """FR-R6: missing required properties and unknown properties are reported with paths."""
    schema = {
        "type": "object",
        "properties": {"user_id": {"type": "string"}},
        "required": ["user_id"],
        "additionalProperties": False,
    }
    assert validate_arguments(schema, {"user_id": "u1"}) == []
    assert validate_arguments(schema, {}) == ["user_id: required property is missing"]
    assert validate_arguments(schema, {"user_id": "u1", "extra": 1}) == ["extra: unknown property"]
    assert validate_arguments(schema, {"user_id": 5}) == ["user_id: expected string, got integer"]


def test_validate_arguments_checks_types_enum_anyof_refs_and_arrays() -> None:
    """FR-R6: the supported JSON-schema subset is validated with precise messages."""
    assert validate_arguments({"type": "object"}, "nope") == [
        "arguments: expected object, got string"
    ]
    assert validate_arguments({"type": "integer"}, 2.0) == []
    assert validate_arguments({"type": "integer"}, 2.5) == [
        "arguments: expected integer, got number"
    ]
    assert validate_arguments({"type": "integer"}, True) == [
        "arguments: expected integer, got boolean"
    ]
    assert validate_arguments({"type": "number"}, 2) == []
    assert validate_arguments({"type": "number"}, False) == [
        "arguments: expected number, got boolean"
    ]
    assert validate_arguments({"type": "boolean"}, 0) == [
        "arguments: expected boolean, got integer"
    ]
    assert validate_arguments({"type": "null"}, None) == []
    assert validate_arguments({"type": ["string", "null"]}, 3) == [
        "arguments: expected string or null, got integer"
    ]
    assert validate_arguments({"enum": ["a", "b"]}, "c") == [
        "arguments: must be one of a, b; got string"
    ]
    assert validate_arguments({"enum": [1, 2]}, True) == [
        "arguments: must be one of 1, 2; got boolean"
    ]
    assert validate_arguments({"enum": [1, 2]}, 1.0) == []
    any_of = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert validate_arguments(any_of, "ok") == []
    assert validate_arguments(any_of, []) == [
        "arguments: value matches none of the alternatives (string, integer)"
    ]
    document = {
        "type": "object",
        "definitions": {"Tag": {"type": "string", "enum": ["red", "blue"]}},
        "properties": {"tag": {"$ref": "#/definitions/Tag"}},
    }
    assert validate_arguments(document, {"tag": "red"}) == []
    assert validate_arguments(document, {"tag": "green"}) == [
        "tag: must be one of red, blue; got string"
    ]
    assert validate_arguments({"properties": {"tag": {"$ref": "#/missing"}}}, {"tag": "x"}) == [
        "tag: unresolved schema reference '#/missing'"
    ]
    assert validate_arguments({"type": "array", "items": {"type": "string"}}, [1]) == [
        "[0]: expected string, got integer"
    ]
    array_schema = {
        "type": "object",
        "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
    }
    assert validate_arguments(array_schema, {"tags": ["a", 2]}) == [
        "tags[1]: expected string, got integer"
    ]
    assert validate_arguments({"type": "object", "properties": {}}, {"a": 1}) == []
    assert validate_arguments(
        {"type": "object", "additionalProperties": {"type": "integer"}}, {"a": "x"}
    ) == ["a: expected integer, got string"]
    assert validate_arguments({"properties": {"a": {}}}, {"a": {"nested": True}}) == []
    assert validate_arguments({"anyOf": [{"type": "string"}]}, 5) == [
        "arguments: value matches none of the alternatives (string)"
    ]
    assert validate_arguments({"type": "fancy"}, object()) == []
    assert validate_arguments({}, {"anything": None}) == []
    assert validate_arguments({"enum": [{"a": [1]}], "type": "object"}, {"a": [1]}) == []


def test_action_hash_binds_session_tool_and_canonical_arguments() -> None:
    """FR-H5: the action hash is sha256 over canonical JSON of session, tool and arguments."""
    first = action_hash("s1", "update_user", {"user_id": "u1", "name": "Ada"})
    second = action_hash("s1", "update_user", {"name": "Ada", "user_id": "u1"})
    assert first == second
    expected = hashlib.sha256(
        canonical_json(
            {
                "session_id": "s1",
                "tool": "update_user",
                "arguments": {"user_id": "u1", "name": "Ada"},
            }
        ).encode("utf-8")
    ).hexdigest()
    assert first == expected
    assert first != action_hash("s2", "update_user", {"user_id": "u1", "name": "Ada"})
    assert first != action_hash("s1", "get_user", {"user_id": "u1", "name": "Ada"})
    assert first != action_hash("s1", "update_user", {"user_id": "u1", "name": "Grace"})


# ---------------------------------------------------------------------------
# Basic step / respond / tool call flow
# ---------------------------------------------------------------------------


def test_step_customer_said_plain_text_becomes_respond_without_tool_call() -> None:
    """FR-R1, FR-R3, FR-R5: plain model text is responded to with a missing-thought trace."""
    state = _state()
    usage = Usage(input_tokens=5, output_tokens=2, cost_usd=0.01, latency_ms=12)
    machine, llm, trace, prompts = _build([say("  Hello there  ", usage=usage)])

    result = machine.step(state, CustomerSaid(text="hi"))

    assert isinstance(result, Respond)
    assert result.message == "Hello there"
    assert result.end_session is False
    assert result.usage == Usage(
        llm_calls=1, input_tokens=5, output_tokens=2, cost_usd=0.01, latency_ms=12
    )
    assert state.step == 1
    assert state.phase == Phase.RUNNING
    assert state.usage == result.usage
    assert state.counters.llm_calls == 1
    check_history(state.history)
    assert isinstance(state.history[0], UserMessageItem)
    assistant = state.history[1]
    assert isinstance(assistant, AssistantMessageItem)
    assert assistant.content == "Hello there"
    assert assistant.thought is None
    assert len(assistant.tool_calls) == 1
    assert assistant.tool_calls[0].name == RESPOND_TOOL_NAME
    assert json.loads(assistant.tool_calls[0].arguments) == {"message": "Hello there"}
    assert state.history[2] == ToolResultItem(
        call_id=assistant.tool_calls[0].call_id, tool=RESPOND_TOOL_NAME, content="delivered"
    )
    assert _types(trace) == [
        "observation.received",
        "llm.completed",
        "react.missing_thought",
        "action.proposed",
        "guardrail.evaluated",
        "message.emitted",
    ]
    assert _events(trace, "react.missing_thought")[0].payload == {
        "call_id": assistant.tool_calls[0].call_id,
        "content": "Hello there",
    }
    assert _events(trace, "message.emitted")[0].payload == {
        "call_id": assistant.tool_calls[0].call_id,
        "message": "Hello there",
        "end_session": False,
    }
    assert len(llm.requests) == 1
    request = llm.requests[0]
    assert request.model == "test-model"
    assert request.system_prompt == prompts.system_prompt
    assert request.tool_choice == "required"
    assert request.session_id == "s1"
    assert request.step == 1
    assert request.args == {}
    assert [schema["function"]["name"] for schema in request.tools] == [
        "get_user",
        "update_user",
        "transfer_to_human_agents",
        "respond_to_user",
    ]
    assert request.messages == [{"role": "user", "content": wrap_customer("hi")}]


def test_step_customer_said_calls_tool_then_tool_returned_continues_history() -> None:
    """FR-R1, FR-R3, FR-R8: tool calls emit without thought and results unblock the next call."""
    state = _state()
    machine, llm, trace, _ = _build(
        [
            call(
                "get_user",
                {"user_id": "u1"},
                call_id="call_a",
                extra=(RawToolCall(call_id="call_b", name="update_user", arguments="{}"),),
            ),
            say("Here is your profile."),
        ]
    )
    # `call` builds JSON without thought; add it via a lambda-like raw reply instead.
    llm = FakeLLM(
        [
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="call_a",
                        name="get_user",
                        arguments=json.dumps({"thought": "Look up the user.", "user_id": "u1"}),
                    ),
                    RawToolCall(call_id="call_b", name="update_user", arguments="{}"),
                ],
                finish_reason="tool_calls",
            ),
            say("Here is your profile."),
        ]
    )
    machine.llm = llm

    first = machine.step(state, CustomerSaid(text="Who am I?"))

    assert isinstance(first, CallTool)
    assert first.call_id == "call_a"
    assert first.tool == "get_user"
    assert first.arguments == {"user_id": "u1"}
    assert "thought" not in first.arguments
    assert first.origin == "model"
    assert first.usage.llm_calls == 1
    assert state.step == 1
    assert state.phase == Phase.RUNNING
    assert _types(trace) == [
        "observation.received",
        "llm.completed",
        "react.extra_calls_dropped",
        "react.thought",
        "action.proposed",
        "guardrail.evaluated",
        "action.emitted",
    ]
    assert _events(trace, "react.extra_calls_dropped")[0].payload == {
        "kept": "get_user",
        "dropped": ["update_user"],
        "count": 1,
    }
    assert _events(trace, "react.thought")[0].payload == {
        "call_id": "call_a",
        "tool": "get_user",
        "thought": "Look up the user.",
    }
    assert _events(trace, "action.proposed")[0].payload == {
        "call_id": "call_a",
        "tool": "get_user",
        "arguments": {"user_id": "u1"},
        "thought": "Look up the user.",
    }
    assert _events(trace, "action.emitted")[0].payload == {
        "call_id": "call_a",
        "tool": "get_user",
        "arguments": {"user_id": "u1"},
        "origin": "model",
    }
    emitted = state.history[-1]
    assert isinstance(emitted, AssistantMessageItem)
    assert emitted.thought == "Look up the user."
    assert emitted.tool_calls[0].call_id == "call_a"
    assert json.loads(emitted.tool_calls[0].arguments) == {"user_id": "u1"}
    with pytest.raises(HistoryInvariantError, match="history ends with unanswered tool call"):
        check_history(state.history)

    second = machine.step(
        state, ToolReturned(call_id="call_a", content='{"user_id": "u1", "name": "Ada"}')
    )

    assert isinstance(second, Respond)
    assert second.message == "Here is your profile."
    assert state.step == 2
    check_history(state.history)
    result_item = state.history[2]
    assert result_item == ToolResultItem(
        call_id="call_a",
        tool="get_user",
        content='{"user_id": "u1", "name": "Ada"}',
        is_error=False,
    )
    observation = _events(trace, "observation.received")[1]
    assert observation.payload == {
        "observation": "tool_returned",
        "call_id": "call_a",
        "tool": "get_user",
        "is_error": False,
        "content": '{"user_id": "u1", "name": "Ada"}',
    }
    assert len(llm.requests) == 2
    messages = llm.requests[1].messages
    assert [message["role"] for message in messages] == ["user", "assistant", "tool"]
    assert messages[1]["tool_calls"][0]["id"] == "call_a"
    assert messages[2] == {
        "role": "tool",
        "tool_call_id": "call_a",
        "name": "get_user",
        "content": wrap_tool_result('{"user_id": "u1", "name": "Ada"}'),
    }
    assert "Look up the user." not in json.dumps(messages[1])


def test_unexpected_tool_result_fails_without_mutating_state() -> None:
    """FR-R1: a tool result that matches no open call is rejected and changes nothing."""
    state = _state(history=[UserMessageItem(text="hi")])
    machine, llm, trace, _ = _build()

    result = machine.step(state, ToolReturned(call_id="nope", content="x"))

    assert result == Fail(
        error_type="unexpected_tool_result",
        detail="no open tool call matches the result id 'nope'",
    )
    assert state.history == [UserMessageItem(text="hi")]
    assert state.step == 0
    assert state.counters.env_errors == 0
    assert llm.requests == []
    assert _types(trace) == ["error.raised"]


def test_unexpected_tool_result_for_mismatched_open_call_keeps_open_call() -> None:
    """FR-R1: a wrong tool result id leaves the open tool call untouched."""
    state = _state()
    machine, llm, _, _ = _build(
        [
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="call_a",
                        name="get_user",
                        arguments=json.dumps({"thought": "Look up.", "user_id": "u1"}),
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    assert isinstance(machine.step(state, CustomerSaid(text="hi")), CallTool)
    snapshot = list(state.history)

    result = machine.step(state, ToolReturned(call_id="call_b", content="x"))

    assert result == Fail(
        error_type="unexpected_tool_result",
        detail="no open tool call matches the result id 'call_b'",
    )
    assert state.history == snapshot
    assert state.step == 1
    assert len(llm.requests) == 1


@pytest.mark.parametrize("phase", [Phase.AWAITING_APPROVAL, Phase.ENDED])
def test_step_in_invalid_phase_fails(phase: Phase) -> None:
    """FR-R1: step refuses to run while waiting for approval or after the session ended."""
    state = _state(phase=phase)
    machine, llm, trace, _ = _build()

    result = machine.step(state, CustomerSaid(text="hello?"))

    assert isinstance(result, Fail)
    assert result.error_type == "invalid_phase"
    assert result.detail == f"cannot step while phase is {phase.value!r}"
    assert state.history == []
    assert state.step == 0
    assert llm.requests == []
    assert _types(trace) == ["error.raised"]


# ---------------------------------------------------------------------------
# Thought handling, schema validation, retries, iteration limits
# ---------------------------------------------------------------------------


def test_thought_is_required_and_stripped_before_emitting() -> None:
    """FR-R2, FR-R3, FR-R6: invalid calls get internal feedback; thought never leaves the tool."""
    state = _state()
    machine, llm, trace, _ = _build(
        [
            call("get_user", {"user_id": "u1"}, call_id="bad"),
            call("get_user", {"user_id": "u1", "thought": "   "}, call_id="blank"),
            LLMReply(
                tool_calls=[
                    RawToolCall(call_id="bad_json", name="get_user", arguments="{bad json"),
                ]
            ),
            LLMReply(
                tool_calls=[
                    RawToolCall(call_id="array", name="get_user", arguments="[1, 2]"),
                ]
            ),
            call("get_user", {"user_id": 7, "thought": "Check type."}, call_id="typed"),
            call("respond_to_user", {"message": "  ", "thought": "Say hi."}, call_id="empty_msg"),
            call("get_user", {"user_id": "u1", "thought": "  Need profile.  "}, call_id="good"),
        ],
        internal_iterations=7,
    )

    result = machine.step(state, CustomerSaid(text="Check my profile"))

    assert isinstance(result, CallTool)
    assert result.call_id == "good"
    assert result.arguments == {"user_id": "u1"}
    assert len(llm.requests) == 7
    assert state.counters.llm_calls == 7
    assert state.usage.llm_calls == 7
    assert result.usage.llm_calls == 7
    feedbacks = [item for item in state.history if isinstance(item, FeedbackItem)]
    errors = [
        json.loads(item.content)["error"]
        for item in state.history
        if isinstance(item, ToolResultItem)
    ]
    assert len(feedbacks) == 6
    assert errors == [
        "the required string property 'thought' is missing",
        "the required string property 'thought' must not be empty",
        "arguments are not valid JSON (Expecting property name enclosed in double quotes)",
        "arguments must be a JSON object, got array",
        "user_id: expected string, got integer",
        "message: must not be empty",
    ]
    # Last invalid call is respond_to_user with a blank message.
    assert errors[-1] == "message: must not be empty"
    assert feedbacks[0].text == (
        "The call to 'get_user' was rejected before reaching any tool: "
        "the required string property 'thought' is missing. "
        "Call exactly one allowed tool with valid arguments. "
        "Allowed tools: get_user, respond_to_user, transfer_to_human_agents, update_user."
    )
    assert feedbacks[1].text.startswith(
        "The call to 'get_user' was rejected before reaching any tool: "
        "the required string property 'thought' must not be empty. "
    )
    assert feedbacks[2].text.startswith(
        "The call to 'get_user' was rejected before reaching any tool: "
        "arguments are not valid JSON (Expecting property name enclosed in double quotes). "
    )
    assert feedbacks[3].text.startswith(
        "The call to 'get_user' was rejected before reaching any tool: "
        "arguments must be a JSON object, got array. "
    )
    assert feedbacks[4].text.startswith(
        "The call to 'get_user' was rejected before reaching any tool: "
        "user_id: expected string, got integer. "
    )
    assert feedbacks[5].text.startswith(
        "The call to 'respond_to_user' was rejected before reaching any tool: "
        "message: must not be empty. "
    )
    # Every rejected call shows up as an error-flagged assistant/tool pair; the valid call
    # has only been emitted and awaits its tool result.
    flagged = [item for item in state.history if isinstance(item, ToolResultItem)]
    assert len(flagged) == 6
    assert all(item.is_error for item in flagged)
    assert isinstance(state.history[-1], AssistantMessageItem)
    assert state.history[-1].tool_calls[0].call_id == "good"
    thought_events = _events(trace, "react.thought")
    assert len(thought_events) == 1
    assert thought_events[0].payload == {
        "call_id": "good",
        "tool": "get_user",
        "thought": "  Need profile.  ",
    }
    proposed = _events(trace, "action.proposed")
    assert len(proposed) == 1
    assert proposed[0].payload["thought"] == "  Need profile.  "


def test_invalid_call_feedback_uses_provider_feedback_prefix() -> None:
    """FR-R6: rejected calls are explained in internal feedback, not customer messages."""
    state = _state()
    machine, llm, _, _ = _build(
        [
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="bad",
                        name="delete_everything",
                        arguments=json.dumps({"thought": "hmm"}),
                    )
                ]
            ),
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="good",
                        name="get_user",
                        arguments=json.dumps({"thought": "Read.", "user_id": "u1"}),
                    )
                ]
            ),
        ]
    )

    result = machine.step(state, CustomerSaid(text="hi"))

    assert isinstance(result, CallTool)
    assert result.arguments == {"user_id": "u1"}
    assert len(llm.requests) == 2
    messages = llm.requests[1].messages
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert messages[2]["content"] == wrap_tool_result(
        canonical_json({"status": "invalid", "error": "unknown tool 'delete_everything'"})
    )
    assert messages[3]["content"] == (
        FEEDBACK_PREFIX + "The call to 'delete_everything' was rejected before reaching any tool: "
        "unknown tool 'delete_everything'. "
        "Call exactly one allowed tool with valid arguments. "
        "Allowed tools: get_user, respond_to_user, transfer_to_human_agents, update_user."
    )


def test_extra_tool_calls_drops_all_but_the_first() -> None:
    """FR-R4: additional tool calls in one reply are dropped and traced."""
    state = _state()
    machine, _llm, trace, _ = _build(
        [
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="first",
                        name="get_user",
                        arguments=json.dumps({"thought": "Read user.", "user_id": "u1"}),
                    ),
                    RawToolCall(call_id="second", name="update_user", arguments="{}"),
                    RawToolCall(call_id="third", name="transfer_to_human_agents", arguments="{}"),
                ]
            ),
            say("Next message."),
        ]
    )

    first = machine.step(state, CustomerSaid(text="hi"))
    assert isinstance(first, CallTool)
    assert first.call_id == "first"
    assert state.history[-1].tool_calls == [
        RawToolCall(
            call_id="first",
            name="get_user",
            arguments=json.dumps({"user_id": "u1"}, ensure_ascii=False, sort_keys=True),
        )
    ]
    assert _events(trace, "react.extra_calls_dropped")[0].payload == {
        "kept": "get_user",
        "dropped": ["update_user", "transfer_to_human_agents"],
        "count": 2,
    }
    second = machine.step(state, ToolReturned(call_id="first", content="ok"))
    assert isinstance(second, Respond)
    assert "extra_calls_dropped" not in _types(trace)[len(_types(trace)) - 6 :]


def test_empty_reply_retries_once_then_falls_back_to_apology() -> None:
    """FR-R5, FR-R7: an empty reply is retried once, then the neutral apology is emitted."""
    state = _state()
    machine, llm, trace, _ = _build([say(""), say("   "), say(""), say("   ")])

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    assert result.message == FALLBACK_MESSAGE
    assert result.end_session is False
    assert len(llm.requests) == 2
    assert state.counters.fallbacks == 1
    assert state.counters.llm_calls == 2
    assert state.usage.llm_calls == 2
    assert _events(trace, "llm.retried")[0].payload == {"reason": "empty_reply"}
    assert _events(trace, "limit.reached")[0].payload == {
        "reason": "empty_reply",
        "detail": "the model returned an empty reply twice",
        "action": "apology",
    }
    assert state.history[-2].tool_calls[0].name == RESPOND_TOOL_NAME
    assert json.loads(state.history[-2].tool_calls[0].arguments) == {"message": FALLBACK_MESSAGE}
    assert state.history[-1].content == "delivered"
    check_history(state.history)

    # A second fallback in the same session must transfer without calling the model again.
    second = machine.step(state, CustomerSaid(text="hello again"))
    assert isinstance(second, CallTool)
    assert second.tool == "transfer_to_human_agents"
    assert second.origin == "guard"
    assert state.phase == Phase.TRANSFERRING
    assert len(llm.requests) == 4
    assert _events(trace, "limit.reached")[1].payload["action"] == "transfer"
    assert _events(trace, "limit.reached")[1].payload["reason"] == "empty_reply"


def test_empty_reply_recovers_after_single_retry() -> None:
    """FR-R5: a retried empty reply that returns text is emitted normally."""
    state = _state()
    machine, llm, trace, _ = _build([say(""), say("Recovered")])

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    assert result.message == "Recovered"
    assert len(llm.requests) == 2
    assert state.counters.fallbacks == 0
    assert _events(trace, "llm.retried")[0].payload == {"reason": "empty_reply"}
    missing = _events(trace, "react.missing_thought")
    assert len(missing) == 1
    assert missing[0].payload == {
        "call_id": state.history[-2].tool_calls[0].call_id,
        "content": "Recovered",
    }


def test_iteration_limit_falls_back_to_apology_without_extra_model_call() -> None:
    """FR-R7: exceeding the internal iteration limit ends the step with a neutral apology."""
    state = _state()
    invalid = call("get_user", {"user_id": "u1"}, call_id="bad")
    machine, llm, trace, _ = _build(
        [invalid, invalid, invalid],
        internal_iterations=3,
    )

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    assert result.message == FALLBACK_MESSAGE
    assert len(llm.requests) == 3
    assert state.counters.llm_calls == 3
    assert state.counters.fallbacks == 1
    assert _events(trace, "limit.reached")[-1].payload == {
        "reason": "iteration_limit",
        "detail": "step used 3 model calls without a valid action",
        "action": "apology",
    }


def test_iteration_limit_second_time_forces_transfer_without_model() -> None:
    """FR-R7: the second limit hit transfers through the transfer tool with no model call."""
    state = _state(counters=Counters(fallbacks=1))
    invalid = call("get_user", {"user_id": "u1"}, call_id="bad")
    machine, llm, trace, _ = _build([invalid], internal_iterations=1)

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, CallTool)
    assert result.tool == "transfer_to_human_agents"
    assert result.origin == "guard"
    assert len(llm.requests) == 1
    assert state.phase == Phase.TRANSFERRING
    assert _events(trace, "limit.reached")[-1].payload == {
        "reason": "iteration_limit",
        "detail": "step used 1 model calls without a valid action",
        "action": "transfer",
    }
    assert result.arguments["summary"].startswith(
        "Transfer reason: iteration_limit (step used 1 model calls without a valid action).\n"
    )


def test_iteration_limit_when_transfer_tool_is_absent_ends_session_with_transfer_message() -> None:
    """FR-R7, FR-R9: without a transfer tool the machine ends with the exact transfer message."""
    state = _state(counters=Counters(fallbacks=1))
    prompts = PromptSet(policy=POLICY, tools=[GET_USER])
    llm = FakeLLM([call("get_user", {"user_id": "u1"}, call_id="bad")])
    trace = NullTrace()
    machine = ReActMachine(
        prompts=prompts,
        llm=llm,
        guard=AllowAllGuard(),
        output_guard=AllowAllOutputGuard(),
        approvals=RecordingApprovals(),
        approval_policy=NoApprovalPolicy(),
        trace=trace,
        clock=FixedClock(),
        model="test-model",
        internal_iterations=1,
    )

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    assert result.message == TRANSFER_MESSAGE
    assert result.end_session is True
    assert state.phase == Phase.ENDED
    assert _types(trace)[-2:] == ["limit.reached", "message.emitted"]
    assert _events(trace, "message.emitted")[0].payload == {
        "call_id": state.history[-2].tool_calls[0].call_id,
        "message": TRANSFER_MESSAGE,
        "end_session": True,
    }
    check_history(state.history)


def test_two_call_mode_think_then_act_fills_thought() -> None:
    """FR-R14: two_call asks for a thought first, then forces the action with it filled in."""
    state = _state()
    machine, llm, trace, _ = _build(
        [
            say("  I should look up the user.  "),
            call("get_user", {"user_id": "u1"}, call_id="act_1"),
        ],
        react_mode="two_call",
    )

    result = machine.step(state, CustomerSaid(text="Who am I?"))

    assert isinstance(result, CallTool)
    assert result.call_id == "act_1"
    assert result.arguments == {"user_id": "u1"}
    assert len(llm.requests) == 2
    think_request, act_request = llm.requests
    assert think_request.tools == []
    assert think_request.tool_choice == "auto"
    assert think_request.messages[-1] == {"role": "user", "content": THINK_INSTRUCTION}
    assert act_request.tool_choice == "required"
    assert len(act_request.tools) == 4
    assert act_request.messages[-3:] == [
        {"role": "user", "content": THINK_INSTRUCTION},
        {"role": "assistant", "content": "I should look up the user."},
        {"role": "user", "content": ACT_INSTRUCTION},
    ]
    assert _types(trace) == [
        "observation.received",
        "llm.completed",
        "llm.completed",
        "react.thought",
        "action.proposed",
        "guardrail.evaluated",
        "action.emitted",
    ]
    assert [e.payload["stage"] for e in _events(trace, "llm.completed")] == ["think", "act"]
    assert _events(trace, "react.thought")[0].payload == {
        "call_id": "act_1",
        "tool": "get_user",
        "thought": "I should look up the user.",
    }
    assert state.counters.llm_calls == 2
    assert result.usage.llm_calls == 2
    proposed = _events(trace, "action.proposed")[0].payload
    assert proposed["thought"] == "I should look up the user."


def test_two_call_mode_keeps_explicit_thought_and_handles_missing_think() -> None:
    """FR-R14, FR-R5: an explicit thought wins and an empty think stage is traced."""
    state = _state()
    machine, llm, trace, _ = _build(
        [
            say(""),
            call("get_user", {"user_id": "u1", "thought": "Explicit."}, call_id="act_1"),
        ],
        react_mode="two_call",
    )

    result = machine.step(state, CustomerSaid(text="Who am I?"))

    assert isinstance(result, CallTool)
    assert len(llm.requests) == 2
    assert _events(trace, "react.missing_thought")[0].payload == {"stage": "think"}
    thought_event = _events(trace, "react.thought")[0]
    assert thought_event.payload["thought"] == "Explicit."


def test_two_call_mode_retries_empty_act_and_handles_invalid_call() -> None:
    """FR-R14, FR-R6: an empty act reply is retried once and an invalid call gets feedback."""
    state = _state()
    machine, llm, trace, _ = _build(
        [
            say("Think first."),
            say(""),
            call("get_user", {"user_id": 7}, call_id="bad_act"),
            say("Think again."),
            call("get_user", {"user_id": "u1", "thought": "Now valid."}, call_id="good_act"),
        ],
        react_mode="two_call",
    )

    result = machine.step(state, CustomerSaid(text="Who am I?"))

    assert isinstance(result, CallTool)
    assert result.call_id == "good_act"
    assert len(llm.requests) == 5
    assert [e.payload for e in _events(trace, "llm.retried")] == [
        {"reason": "empty_reply", "stage": "act"}
    ]
    assert [e.payload["stage"] for e in _events(trace, "llm.completed")] == [
        "think",
        "act",
        "act",
        "think",
        "act",
    ]
    assert _events(trace, "react.thought")[0].payload["thought"] == "Now valid."
    flagged = [item for item in state.history if isinstance(item, FeedbackItem)]
    assert len(flagged) == 1
    assert "user_id: expected string, got integer" in flagged[0].text


def test_two_call_mode_rejects_turn_when_fewer_than_two_iterations_remain() -> None:
    """FR-R14, FR-R7: a two_call turn needs two remaining model calls, else it falls back."""
    state = _state()
    machine, llm, trace, _ = _build(
        [say("never used")], react_mode="two_call", internal_iterations=1
    )

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    assert result.message == FALLBACK_MESSAGE
    assert llm.requests == []
    assert _events(trace, "limit.reached")[-1].payload == {
        "reason": "iteration_limit",
        "detail": "a two_call turn needs two model calls; 0 of 1 already used",
        "action": "apology",
    }


def test_two_call_mode_second_empty_act_falls_back() -> None:
    """FR-R14, FR-R5: two consecutive empty act replies trigger the fallback message."""
    state = _state()
    machine, llm, _trace, _ = _build(
        [say("Think."), say(""), say(""), say("fallback text")],
        react_mode="two_call",
    )

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    assert result.message == FALLBACK_MESSAGE
    assert len(llm.requests) == 3


# ---------------------------------------------------------------------------
# System prompt stability & request shape (FR-R10)
# ---------------------------------------------------------------------------


def test_system_prompt_is_verbatim_and_byte_identical_across_turns() -> None:
    """FR-R10: policy is verbatim and the system prompt never changes within a session."""
    state = _state()
    machine, llm, _, prompts = _build(
        [
            say("First"),
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="c1",
                        name="get_user",
                        arguments=json.dumps({"thought": "Read.", "user_id": "u1"}),
                    )
                ]
            ),
            say("Second"),
        ]
    )

    first = machine.step(state, CustomerSaid(text="one"))
    assert isinstance(first, Respond)
    second = machine.step(state, CustomerSaid(text="two"))
    assert isinstance(second, CallTool)
    third = machine.step(state, ToolReturned(call_id="c1", content="ok"))
    assert isinstance(third, Respond)

    assert len(llm.requests) == 3
    system_prompts = [request.system_prompt for request in llm.requests]
    assert len(set(system_prompts)) == 1
    assert system_prompts[0] == prompts.system_prompt
    assert POLICY in system_prompts[0]
    assert system_prompts[0].encode("utf-8") == prompts.system_prompt.encode("utf-8")
    assert all(request.model == "test-model" for request in llm.requests)
    assert [request.step for request in llm.requests] == [1, 2, 3]
    # History grows monotonically while the system prompt stays fixed.
    assert len(llm.requests[0].messages) < len(llm.requests[1].messages)
    assert len(llm.requests[1].messages) < len(llm.requests[2].messages)


def test_llm_args_are_forwarded_to_every_request() -> None:
    """FR-R10, FR-R14: configured llm args reach every provider request unchanged."""
    state = _state()
    machine, llm, _, _ = _build([say("hi")], llm_args={"temperature": 0.1, "max_tokens": 512})

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    assert llm.requests[0].args == {"temperature": 0.1, "max_tokens": 512}
    assert llm.requests[0].args is not machine.llm_args


# ---------------------------------------------------------------------------
# State round trip (FR-R11)
# ---------------------------------------------------------------------------


def test_state_round_trip_json_and_step_are_deterministic() -> None:
    """FR-R11: reloading AgentState from JSON gives the same step result as in-memory state."""
    state = _state()
    reply = LLMReply(
        tool_calls=[
            RawToolCall(
                call_id="c1",
                name="get_user",
                arguments=json.dumps({"thought": "Read.", "user_id": "u1"}),
            )
        ],
        finish_reason="tool_calls",
    )
    first_machine, _, _, _ = _build([reply])
    result = first_machine.step(state, CustomerSaid(text="Who am I?"))
    assert isinstance(result, CallTool)
    raw = state.to_json()
    reloaded = AgentState.from_json(raw)
    assert reloaded.to_json() == raw
    assert reloaded == state
    assert isinstance(reloaded.history[-1], AssistantMessageItem)
    assert reloaded.phase == Phase.RUNNING

    next_reply = say("You are Ada.")
    in_memory_machine, in_memory_llm, _, _ = _build([next_reply])
    reloaded_machine, reloaded_llm, _, _ = _build([next_reply])
    in_memory_result = in_memory_machine.step(state, ToolReturned(call_id="c1", content="Ada"))
    reloaded_result = reloaded_machine.step(reloaded, ToolReturned(call_id="c1", content="Ada"))
    assert in_memory_result == reloaded_result
    assert in_memory_llm.requests[0] == reloaded_llm.requests[0]


# ---------------------------------------------------------------------------
# Approvals, evidence, blocks, guards (machine side of FR-H*)
# ---------------------------------------------------------------------------


def test_approval_pending_pauses_and_resume_approved_emits() -> None:
    """FR-R1, FR-H4, FR-H5: a needed approval pauses with AwaitApproval and resumes on approval."""
    state = _state()
    output_guard = ScriptedOutputGuard(Allow())
    policy = ScriptedPolicy(needed=True)
    approvals = RecordingApprovals()
    machine, llm, trace, _ = _build(
        [
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="upd",
                        name="update_user",
                        arguments=json.dumps(
                            {"thought": "Update the name.", "user_id": "u1", "name": "Ada"}
                        ),
                    )
                ],
                finish_reason="tool_calls",
                usage=Usage(input_tokens=11, output_tokens=4, cost_usd=0.02, latency_ms=30),
            ),
            say("All set."),
        ],
        output_guard=output_guard,
        approval_policy=policy,
        approvals=approvals,
        approval_timeout_seconds=600,
    )

    paused = machine.step(state, CustomerSaid(text="Rename me to Ada"))
    assert isinstance(paused, AwaitApproval)
    assert paused.approval_id.startswith("apr_")
    assert paused.expires_at == NOW + timedelta(seconds=600)
    assert state.phase == Phase.AWAITING_APPROVAL
    assert state.pending is not None
    assert state.pending.tool == "update_user"
    assert state.pending.arguments == {"user_id": "u1", "name": "Ada"}
    assert state.pending_approval_id == paused.approval_id
    assert len(approvals.requests) == 1
    request = approvals.requests[0]
    assert request.session_id == "s1"
    assert request.step == 1
    assert request.tool == "update_user"
    assert request.arguments == {"user_id": "u1", "name": "Ada"}
    assert request.action_hash == action_hash("s1", "update_user", {"user_id": "u1", "name": "Ada"})
    assert request.thought == "Update the name."
    assert request.last_customer_message == "Rename me to Ada"
    assert request.created_at == NOW
    assert request.expires_at == NOW + timedelta(seconds=600)
    assert _types(trace) == [
        "observation.received",
        "llm.completed",
        "react.thought",
        "action.proposed",
        "guardrail.evaluated",
        "approval.requested",
    ]
    assert len(llm.requests) == 1

    resumed = machine.resume(
        state, ApprovalDecision(type="approved", approval_id=paused.approval_id)
    )
    assert isinstance(resumed, CallTool)
    assert resumed.call_id == "upd"
    assert resumed.tool == "update_user"
    assert resumed.arguments == {"user_id": "u1", "name": "Ada"}
    assert resumed.origin == "model"
    assert resumed.usage.llm_calls == 0
    assert state.phase == Phase.RUNNING
    assert state.pending is None
    assert state.pending_approval_id is None
    assert approvals.consumed == [
        (paused.approval_id, action_hash("s1", "update_user", {"user_id": "u1", "name": "Ada"}))
    ]
    assert [e.type for e in trace.events[-3:]] == [
        "approval.decided",
        "guardrail.evaluated",
        "action.emitted",
    ]
    emitted = _events(trace, "action.emitted")[0].payload
    assert emitted == {
        "call_id": "upd",
        "tool": "update_user",
        "arguments": {"user_id": "u1", "name": "Ada"},
        "origin": "model",
        "approval_id": paused.approval_id,
    }
    assert len(llm.requests) == 1
    with pytest.raises(HistoryInvariantError, match="history ends with unanswered tool call 'upd'"):
        check_history(state.history)

    finished = machine.step(state, ToolReturned(call_id="upd", content='{"ok": true}'))
    assert isinstance(finished, Respond)
    assert finished.message == "All set."
    assert finished.usage.llm_calls == 1
    assert len(llm.requests) == 2
    assert [e.type for e in trace.events[-6:]] == [
        "observation.received",
        "llm.completed",
        "react.missing_thought",
        "action.proposed",
        "guardrail.evaluated",
        "message.emitted",
    ]
    check_history(state.history)


def test_resume_reject_and_expire_give_feedback_and_continue() -> None:
    """FR-H4: rejected/expired decisions feed back into history and ask the model again."""
    for decision_type, reason, expected_reason in [
        ("rejected", None, "rejected by the reviewer"),
        ("expired", None, "approval request expired"),
        ("rejected", "wrong name", "wrong name"),
    ]:
        state = _state(
            phase=Phase.AWAITING_APPROVAL,
            pending=ToolCallProposal(
                call_id="upd",
                tool="update_user",
                arguments={"user_id": "u1", "name": "Ada"},
                thought="Rename.",
            ),
            pending_approval_id="apr_1",
        )
        machine, llm, _trace, _ = _build([say("Okay, I will not do that.")])
        decision = ApprovalDecision(type=decision_type, approval_id="apr_1", reason=reason)

        result = machine.resume(state, decision)

        assert isinstance(result, Respond)
        assert result.message == "Okay, I will not do that."
        assert state.phase == Phase.RUNNING
        assert state.pending is None
        assert state.pending_approval_id is None
        feedback = [item for item in state.history if isinstance(item, FeedbackItem)]
        assert len(feedback) == 1
        assert feedback[0].text == (
            f"The action was not approved ({decision_type}): {expected_reason}. "
            "Do not repeat it unchanged; explain or change the plan."
        )
        tool_result = [
            item
            for item in state.history
            if isinstance(item, ToolResultItem) and item.tool == "update_user"
        ][-1]
        assert tool_result.is_error is False
        assert json.loads(tool_result.content) == {
            "status": decision_type,
            "reason": expected_reason,
            "next": (
                "Do not repeat this exact action. Adjust the plan or tell the "
                "customer what the reviewer said."
            ),
        }
        assert llm.requests[0].messages[-1] == {
            "role": "user",
            "content": FEEDBACK_PREFIX + feedback[0].text,
        }
        check_history(state.history)


def test_resume_edited_decision_revalidates_and_emits_edited_arguments() -> None:
    """FR-H4, FR-R6: edited arguments are re-validated and the edited action is emitted."""
    state = _state(
        phase=Phase.AWAITING_APPROVAL,
        pending=ToolCallProposal(
            call_id="upd",
            tool="update_user",
            arguments={"user_id": "u1", "name": "Ada"},
            thought="Rename.",
        ),
        pending_approval_id="apr_1",
    )
    approvals = RecordingApprovals()
    machine, llm, _trace, _ = _build([], approvals=approvals)
    decision = ApprovalDecision(
        type="edited",
        approval_id="apr_1",
        arguments={"user_id": "u1", "name": "Grace"},
        reason="Use the legal name",
    )

    result = machine.resume(state, decision)

    assert isinstance(result, CallTool)
    assert result.call_id == "upd"
    assert result.arguments == {"user_id": "u1", "name": "Grace"}
    assert result.origin == "model"
    assert llm.requests == []
    assert approvals.consumed == [
        ("apr_1", action_hash("s1", "update_user", {"user_id": "u1", "name": "Grace"}))
    ]
    assert state.phase == Phase.RUNNING
    with pytest.raises(HistoryInvariantError, match="history ends with unanswered tool call 'upd'"):
        check_history(state.history)


def test_resume_edited_decision_rejects_invalid_edits() -> None:
    """FR-H4: malformed edited decisions fail with invalid_edit and never consume."""
    cases: list[tuple[ApprovalDecision, str]] = [
        (
            ApprovalDecision(type="edited", approval_id="apr_1"),
            "an edited decision must include its arguments",
        ),
        (
            ApprovalDecision(
                type="edited",
                approval_id="apr_1",
                arguments={"user_id": "u1", "thought": "sneaky"},
            ),
            "edited arguments must not contain 'thought'",
        ),
        (
            ApprovalDecision(type="edited", approval_id="apr_1", arguments={"name": "Grace"}),
            "user_id: required property is missing",
        ),
        (
            ApprovalDecision(
                type="edited",
                approval_id="apr_1",
                arguments={"user_id": "u1", "name": "Ada", "extra": 1},
            ),
            "extra: unknown property",
        ),
        (
            ApprovalDecision(
                type="approved",
                approval_id="apr_1",
                arguments={"user_id": "u1", "name": "Grace"},
            ),
            "only an edited decision may carry arguments",
        ),
    ]
    for decision, expected_detail in cases:
        state = _state(
            phase=Phase.AWAITING_APPROVAL,
            pending=ToolCallProposal(
                call_id="upd",
                tool="update_user",
                arguments={"user_id": "u1", "name": "Ada"},
            ),
            pending_approval_id="apr_1",
        )
        approvals = RecordingApprovals()
        machine, _, _, _ = _build([], approvals=approvals)
        result = machine.resume(state, decision)
        assert isinstance(result, Fail)
        assert result.error_type == "invalid_edit"
        assert result.detail == expected_detail
        assert approvals.consumed == []


def test_resume_errors_for_wrong_phase_missing_pending_and_mismatch() -> None:
    """FR-R1, FR-H4: resume validates phase, pending approval and approval id."""
    machine, llm, trace, _ = _build()
    running = _state()
    decision = ApprovalDecision(type="approved", approval_id="apr_1")
    result = machine.resume(running, decision)
    assert isinstance(result, Fail)
    assert result.error_type == "invalid_phase"
    assert result.detail == "cannot resume while phase is 'running'"

    awaiting_without_pending = _state(phase=Phase.AWAITING_APPROVAL)
    result = machine.resume(awaiting_without_pending, decision)
    assert isinstance(result, Fail)
    assert result.error_type == "invalid_phase"
    assert result.detail == "no approval is pending"

    mismatched = _state(
        phase=Phase.AWAITING_APPROVAL,
        pending=ToolCallProposal(
            call_id="upd", tool="update_user", arguments={"user_id": "u1", "name": "Ada"}
        ),
        pending_approval_id="apr_1",
    )
    result = machine.resume(mismatched, ApprovalDecision(type="approved", approval_id="apr_2"))
    assert isinstance(result, Fail)
    assert result.error_type == "approval_mismatch"
    assert result.detail == "decision is for 'apr_2', pending approval is 'apr_1'"
    assert mismatched.phase == Phase.AWAITING_APPROVAL
    assert mismatched.pending is not None
    assert llm.requests == []
    assert _types(trace) == ["error.raised", "error.raised", "error.raised"]


def test_approval_shadowed_emits_without_waiting() -> None:
    """FR-H2: a shadowed approval traces the would-be request and still emits the action."""
    state = _state()
    approvals = RecordingApprovals(ApprovalShadowed(approval_id="apr_shadow", would_require=True))
    machine, _, trace, _ = _build(
        [
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="upd",
                        name="update_user",
                        arguments=json.dumps(
                            {"thought": "Update.", "user_id": "u1", "name": "Ada"}
                        ),
                    )
                ]
            )
        ],
        approval_policy=ScriptedPolicy(needed=True),
        approvals=approvals,
    )

    result = machine.step(state, CustomerSaid(text="rename"))

    assert isinstance(result, CallTool)
    assert result.call_id == "upd"
    assert state.phase == Phase.RUNNING
    assert state.pending is None
    assert approvals.consumed == []
    assert _events(trace, "approval.shadowed")[0].payload == {
        "approval_id": "apr_shadow",
        "tool": "update_user",
        "action_hash": action_hash("s1", "update_user", {"user_id": "u1", "name": "Ada"}),
        "would_require": True,
    }


def test_approval_request_immediate_decision_is_processed_inline() -> None:
    """FR-H4: a transport that returns a decided outcome inline resolves without pausing."""
    state = _state()
    approvals = RecordingApprovals(
        lambda req: ApprovalDecided(
            approval_id=req.approval_id,
            status="approved",
        )
    )
    machine, _, trace, _ = _build(
        [
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="upd",
                        name="update_user",
                        arguments=json.dumps(
                            {"thought": "Update.", "user_id": "u1", "name": "Ada"}
                        ),
                    )
                ]
            )
        ],
        approval_policy=ScriptedPolicy(needed=True),
        approvals=approvals,
    )

    result = machine.step(state, CustomerSaid(text="rename"))

    assert isinstance(result, CallTool)
    assert state.phase == Phase.RUNNING
    assert len(approvals.consumed) == 1
    decided = _events(trace, "approval.decided")[0].payload
    assert decided["status"] == "approved"
    assert decided["approval_id"] == approvals.requests[0].approval_id


def test_resume_edited_decision_rechecks_output_guard_and_action_guard() -> None:
    """FR-H4: edited responses are re-checked by the output guard and can be blocked."""
    state = _state(
        phase=Phase.AWAITING_APPROVAL,
        pending=ToolCallProposal(
            call_id="r1",
            tool=RESPOND_TOOL_NAME,
            arguments={"message": "original"},
            thought="Reply.",
        ),
        pending_approval_id="apr_1",
    )
    output_guard = ScriptedOutputGuard(
        Block(rule_id="OUT-1", reason="unsafe", next="rewrite it"),
        Allow(),
    )
    machine, llm, _trace, _ = _build(
        [say("Implicit message from continuation")],
        output_guard=output_guard,
        approvals=RecordingApprovals(),
    )
    decision = ApprovalDecision(
        type="edited",
        approval_id="apr_1",
        arguments={"message": "edited message"},
    )

    result = machine.resume(state, decision)

    assert isinstance(result, Respond)
    assert result.message == "Implicit message from continuation"
    # First proposal was blocked by the output guard, then the loop returned to the model.
    assert output_guard.messages == ["edited message", "Implicit message from continuation"]
    feedback = [item for item in state.history if isinstance(item, FeedbackItem)]
    assert "OUT-1" in feedback[0].text
    assert len(llm.requests) == 1


def test_resume_edited_tool_decision_rechecks_action_guard_can_block() -> None:
    """FR-H4: edited tool arguments re-enter the action guard; a block is fed back to the model."""
    state = _state(
        phase=Phase.AWAITING_APPROVAL,
        pending=ToolCallProposal(
            call_id="upd", tool="update_user", arguments={"user_id": "u1", "name": "Ada"}
        ),
        pending_approval_id="apr_1",
    )
    guard = ScriptedGuard(Block(rule_id="RULE-X", reason="not allowed", next="ask the customer"))
    machine, llm, _trace, _ = _build(
        [say("Okay, I will ask first.")],
        guard=guard,
        approvals=RecordingApprovals(),
    )
    decision = ApprovalDecision(
        type="edited",
        approval_id="apr_1",
        arguments={"user_id": "u1", "name": "Grace"},
    )

    result = machine.resume(state, decision)

    assert isinstance(result, Respond)
    assert result.message == "Okay, I will ask first."
    assert guard.proposals[0][0].arguments == {"user_id": "u1", "name": "Grace"}
    assert state.counters.blocks_by_action == {
        action_hash("s1", "update_user", {"user_id": "u1", "name": "Grace"}): 1
    }
    feedback = [item for item in state.history if isinstance(item, FeedbackItem)]
    assert feedback[0].text == (
        "The call to 'update_user' was blocked by rule RULE-X. not allowed Next: ask the customer"
    )
    assert len(llm.requests) == 1


@pytest.mark.parametrize(
    ("setup", "expected_error"),
    [
        ("request", "approval_error"),
        ("consume", "approval_error"),
        ("guard", "guard_error"),
    ],
)
def test_exceptions_from_ports_become_fail(setup: str, expected_error: str) -> None:
    """FR-R1, FR-R6: port failures are converted into Fail instead of crashing the agent."""
    state = _state()
    reply = LLMReply(
        tool_calls=[
            RawToolCall(
                call_id="upd",
                name="update_user",
                arguments=json.dumps({"thought": "Update.", "user_id": "u1", "name": "Ada"}),
            )
        ]
    )
    if setup == "request":
        approvals = RecordingApprovals(request_error=RuntimeError("disk full"))
        machine, _llm, trace, _ = _build(
            [reply],
            approval_policy=ScriptedPolicy(needed=True),
            approvals=approvals,
        )
        result = machine.step(state, CustomerSaid(text="rename"))
        assert result == Fail(error_type="approval_error", detail="disk full")
        assert state.phase == Phase.RUNNING
    elif setup == "consume":
        state = _state(
            phase=Phase.AWAITING_APPROVAL,
            pending=ToolCallProposal(
                call_id="upd",
                tool="update_user",
                arguments={"user_id": "u1", "name": "Ada"},
            ),
            pending_approval_id="apr_1",
        )
        approvals = RecordingApprovals(consume_error=RuntimeError("already used"))
        machine, _llm, trace, _ = _build([], approvals=approvals)
        result = machine.resume(state, ApprovalDecision(type="approved", approval_id="apr_1"))
        assert result == Fail(error_type="approval_error", detail="already used")
    else:
        guard = ScriptedGuard(RuntimeError("boom"))
        machine, _llm, trace, _ = _build(
            [
                LLMReply(
                    tool_calls=[
                        RawToolCall(
                            call_id="upd",
                            name="update_user",
                            arguments=json.dumps(
                                {"thought": "Update.", "user_id": "u1", "name": "Ada"}
                            ),
                        )
                    ]
                )
            ],
            guard=guard,
        )
        result = machine.step(state, CustomerSaid(text="rename"))
        assert result == Fail(error_type="guard_error", detail="action guard raised: boom")
    assert isinstance(result, Fail)
    assert result.error_type == expected_error
    expected_traces = {
        "request": [
            "observation.received",
            "llm.completed",
            "react.thought",
            "action.proposed",
            "guardrail.evaluated",
            "error.raised",
        ],
        "consume": ["approval.decided", "guardrail.evaluated", "error.raised"],
        "guard": [
            "observation.received",
            "llm.completed",
            "react.thought",
            "action.proposed",
            "error.raised",
        ],
    }
    assert _types(trace) == expected_traces[setup]


def test_output_guard_exception_and_need_evidence_become_guard_error() -> None:
    """FR-R6: output guard exceptions and impossible NeedEvidence verdicts yield guard_error."""
    for output_guard, expected in [
        (ScriptedOutputGuard(RuntimeError("bad filter")), "output guard raised: bad filter"),
        (
            ScriptedOutputGuard(
                NeedEvidence(
                    rule_id="R", calls=[EvidenceCall(call_id="", tool="get_user", arguments={})]
                )
            ),
            "output guard asked for tool evidence, which makes no sense",
        ),
    ]:
        state = _state()
        machine, _, trace, _ = _build([say("hello")], output_guard=output_guard)
        result = machine.step(state, CustomerSaid(text="hi"))
        assert result == Fail(error_type="guard_error", detail=expected)
        assert _types(trace)[-1] == "error.raised"


def test_evidence_verdict_emits_read_call_and_keeps_pending_proposal() -> None:
    """FR-R6, FR-R8: NeedEvidence emits a guard-origin READ call and keeps the proposal pending."""
    state = _state()
    guard = ScriptedGuard(
        NeedEvidence(
            rule_id="RULE-NEED",
            calls=[
                EvidenceCall(call_id="", tool="get_user", arguments={"user_id": "u1"}),
            ],
        ),
        Allow(),
    )
    machine, llm, trace, _ = _build(
        [
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="upd",
                        name="update_user",
                        arguments=json.dumps(
                            {"thought": "Update.", "user_id": "u1", "name": "Ada"}
                        ),
                    )
                ]
            )
        ],
        guard=guard,
    )

    first = machine.step(state, CustomerSaid(text="rename"))

    assert isinstance(first, CallTool)
    assert first.tool == "get_user"
    assert first.arguments == {"user_id": "u1"}
    assert first.origin == "guard"
    assert first.call_id.startswith("call_")
    assert state.pending is not None
    assert state.pending.tool == "update_user"
    assert state.step == 1
    assert len(llm.requests) == 1
    assert _types(trace) == [
        "observation.received",
        "llm.completed",
        "react.thought",
        "action.proposed",
        "guardrail.evaluated",
        "evidence.requested",
        "action.emitted",
    ]
    assert _events(trace, "evidence.requested")[0].payload == {
        "rule_id": "RULE-NEED",
        "call_id": first.call_id,
        "tool": "get_user",
        "arguments": {"user_id": "u1"},
    }
    assert _events(trace, "action.emitted")[0].payload == {
        "call_id": first.call_id,
        "tool": "get_user",
        "arguments": {"user_id": "u1"},
        "origin": "guard",
    }
    evaluated = _events(trace, "guardrail.evaluated")[0].payload
    assert evaluated["stage"] == "action"
    assert evaluated["verdict"]["type"] == "need_evidence"

    second = machine.step(state, ToolReturned(call_id=first.call_id, content='{"user_id": "u1"}'))
    assert isinstance(second, CallTool)
    assert second.tool == "update_user"
    assert second.call_id == "upd"
    assert state.pending is None
    # The pending proposal is re-evaluated by the guard without another model call.
    assert len(llm.requests) == 1
    assert len(guard.proposals) == 2
    assert guard.proposals[1][0].tool == "update_user"


def test_evidence_requires_known_read_tool_with_calls() -> None:
    """FR-R6: invalid need_evidence verdicts become guard_error."""
    cases = [
        (
            NeedEvidence(rule_id="R", calls=[]),
            "need_evidence verdict has no calls",
        ),
        (
            NeedEvidence(
                rule_id="R",
                calls=[EvidenceCall(call_id="c", tool="update_user", arguments={})],
            ),
            "evidence call 'update_user' must be a known read tool",
        ),
        (
            NeedEvidence(
                rule_id="R",
                calls=[EvidenceCall(call_id="c", tool="nope", arguments={})],
            ),
            "evidence call 'nope' must be a known read tool",
        ),
    ]
    for verdict, expected in cases:
        state = _state()
        guard = ScriptedGuard(verdict)
        machine, _, _, _ = _build(
            [
                LLMReply(
                    tool_calls=[
                        RawToolCall(
                            call_id="upd",
                            name="update_user",
                            arguments=json.dumps(
                                {"thought": "Update.", "user_id": "u1", "name": "Ada"}
                            ),
                        )
                    ]
                )
            ],
            guard=guard,
        )
        result = machine.step(state, CustomerSaid(text="rename"))
        assert result == Fail(error_type="guard_error", detail=expected)


def test_blocked_action_is_never_emitted_and_feeds_back_then_hides_other_tools() -> None:
    """FR-R6: blocked actions are hidden from tools after two blocks of the same action."""
    state = _state()
    block = Block(rule_id="RULE-1", reason="cannot do that", next="offer an alternative")
    guard = ScriptedGuard(block, block)
    machine, llm, trace, _ = _build(
        [
            call(
                "update_user",
                {"user_id": "u1", "name": "Ada", "thought": "Try update."},
                call_id="c1",
            ),
            call(
                "update_user",
                {"user_id": "u1", "name": "Ada", "thought": "Try again."},
                call_id="c2",
            ),
            call("get_user", {"user_id": "u1", "thought": "Read first."}, call_id="c3"),
            call(
                "respond_to_user",
                {"message": "I cannot do that.", "thought": "Explain."},
                call_id="c4",
            ),
        ],
        guard=guard,
    )

    result = machine.step(state, CustomerSaid(text="rename me"))
    assert isinstance(result, Respond)
    assert result.message == "I cannot do that."
    digest = action_hash("s1", "update_user", {"user_id": "u1", "name": "Ada"})
    assert state.counters.blocks_by_action == {digest: 2}
    assert _types(trace).count("action.emitted") == 0
    assert _types(trace).count("message.emitted") == 1
    blocked_results = [
        item
        for item in state.history
        if isinstance(item, ToolResultItem) and item.tool == "update_user"
    ]
    assert len(blocked_results) == 2
    assert all(item.is_error is False for item in blocked_results)
    assert json.loads(blocked_results[0].content) == {
        "status": "blocked",
        "rule": "RULE-1",
        "reason": "cannot do that",
        "next": "offer an alternative",
    }
    feedbacks = [item for item in state.history if isinstance(item, FeedbackItem)]
    assert [f.text for f in feedbacks] == [
        *[
            "The call to 'update_user' was blocked by rule RULE-1. "
            "cannot do that Next: offer an alternative"
        ]
        * 2,
        "The call to 'get_user' was rejected before reaching any tool: "
        "unknown tool 'get_user'. Call exactly one allowed tool with valid arguments. "
        "Allowed tools: respond_to_user, transfer_to_human_agents.",
    ]
    # After the second block of the same action, only respond + transfer tools are offered.
    assert len(llm.requests) == 4
    for request in llm.requests[2:]:
        assert [schema["function"]["name"] for schema in request.tools] == [
            "transfer_to_human_agents",
            "respond_to_user",
        ]


def test_blocked_action_does_not_trigger_visibility_limit_after_one_block() -> None:
    """FR-R6: one block keeps all tools; a different action still passes the guard."""
    state = _state()
    guard = ScriptedGuard(
        Block(rule_id="RULE-1", reason="no", next="ask"),
        Allow(),
    )
    machine, llm, _, _ = _build(
        [
            call("update_user", {"user_id": "u1", "name": "Ada", "thought": "Try."}, call_id="c1"),
            call("get_user", {"user_id": "u1", "thought": "Read."}, call_id="c2"),
        ],
        guard=guard,
    )

    result = machine.step(state, CustomerSaid(text="rename me"))

    assert isinstance(result, CallTool)
    assert result.tool == "get_user"
    assert len(llm.requests[1].tools) == 4


def test_guardrail_evaluated_trace_includes_block_details() -> None:
    """FR-R6: guardrail.evaluated records rule details and a stable action hash."""
    state = _state()
    block = Block(rule_id="R-9", reason="why not", next="do X")
    guard = ScriptedGuard(block)
    machine, llm, trace, _ = _build(
        [
            call(
                "update_user",
                {"user_id": "u1", "name": "Ada", "thought": "Try."},
                call_id="c1",
            ),
            say("Okay, I will not do that."),
        ],
        guard=guard,
    )

    result = machine.step(state, CustomerSaid(text="rename me"))

    assert isinstance(result, Respond)
    assert result.message == "Okay, I will not do that."
    assert len(llm.requests) == 2
    evaluated_events = _events(trace, "guardrail.evaluated")
    assert len(evaluated_events) == 2
    evaluated = evaluated_events[0].payload
    assert evaluated == {
        "stage": "action",
        "tool": "update_user",
        "action_hash": action_hash("s1", "update_user", {"user_id": "u1", "name": "Ada"}),
        "verdict": {"type": "block", "rule_id": "R-9", "reason": "why not", "next": "do X"},
        "rule_id": "R-9",
        "reason": "why not",
        "next": "do X",
    }
    assert evaluated_events[1].payload == {
        "stage": "output",
        "tool": RESPOND_TOOL_NAME,
        "action_hash": action_hash(
            "s1", RESPOND_TOOL_NAME, {"message": "Okay, I will not do that."}
        ),
        "verdict": {"type": "allow"},
    }


def test_transfer_tool_success_ends_session_without_model_call() -> None:
    """FR-R9: a successful transfer_tool call emits the exact transfer message and ends."""
    state = _state()
    machine, llm, trace, _ = _build(
        [
            call(
                "transfer_to_human_agents",
                {"summary": "Customer needs a human.", "thought": "Escalate."},
                call_id="tr1",
            )
        ]
    )

    first = machine.step(state, CustomerSaid(text="Agent please"))
    assert isinstance(first, CallTool)
    assert first.tool == "transfer_to_human_agents"
    assert first.origin == "model"
    assert state.phase == Phase.TRANSFERRING
    assert len(llm.requests) == 1

    second = machine.step(state, ToolReturned(call_id="tr1", content="Successfully transferred"))

    assert isinstance(second, Respond)
    assert second.message == "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."
    assert second.end_session is True
    assert state.phase == Phase.ENDED
    assert len(llm.requests) == 1
    assert _events(trace, "message.emitted")[0].payload["message"] == TRANSFER_MESSAGE
    assert _events(trace, "message.emitted")[0].payload["end_session"] is True
    check_history(state.history)


def test_transfer_tool_error_returns_to_running_and_continues() -> None:
    """FR-R9: a failed transfer tool call returns the session to running for the model."""
    state = _state()
    machine, llm, _, _ = _build(
        [
            call(
                "transfer_to_human_agents",
                {"summary": "Escalate.", "thought": "Escalate."},
                call_id="tr1",
            ),
            say("Sorry, transfer failed. How else can I help?"),
        ]
    )
    assert isinstance(machine.step(state, CustomerSaid(text="Agent")), CallTool)
    assert state.phase == Phase.TRANSFERRING

    result = machine.step(
        state, ToolReturned(call_id="tr1", content="Error: no agents", is_error=True)
    )

    assert isinstance(result, Respond)
    assert result.message == "Sorry, transfer failed. How else can I help?"
    assert state.phase == Phase.RUNNING
    assert state.counters.env_errors == 1
    assert len(llm.requests) == 2


def test_customer_said_during_transfer_returns_to_running() -> None:
    """FR-R9: a new customer message while transferring resumes the normal running phase."""
    state = _state(phase=Phase.TRANSFERRING)
    machine, _, _, _ = _build([say("Still here!")])

    result = machine.step(state, CustomerSaid(text="Hello?"))

    assert isinstance(result, Respond)
    assert result.message == "Still here!"
    assert state.phase == Phase.RUNNING


def test_env_errors_threshold_forces_transfer_without_model_call() -> None:
    """FR-R7: reaching the environment-error threshold transfers with a summary, no LLM call."""
    state = _state(counters=Counters(env_errors=8))
    machine, llm, trace, _ = _build([])

    result = machine.step(state, CustomerSaid(text="please help"))

    assert isinstance(result, CallTool)
    assert result.tool == "transfer_to_human_agents"
    assert result.origin == "guard"
    assert result.arguments["summary"] == (
        "Transfer reason: env_errors "
        "(8 environment errors reached the transfer threshold).\n"
        "Domain: mock. Steps: 1. Tool calls: 0. Environment errors: 8. Model calls: 0.\n"
        "Last customer message: please help"
    )
    assert state.phase == Phase.TRANSFERRING
    assert state.step == 1
    assert llm.requests == []
    assert _types(trace) == ["observation.received", "limit.reached", "action.emitted"]
    assert _events(trace, "limit.reached")[0].payload == {
        "reason": "env_errors",
        "detail": "8 environment errors reached the transfer threshold",
        "action": "transfer",
    }


def test_transfer_summary_lists_tool_calls_and_truncates_last_message() -> None:
    """FR-R9: the forced transfer summary counts tool calls, ignores responses and truncates."""
    long_message = "x" * 2500
    state = _state(
        domain="airline",
        step=4,
        counters=Counters(env_errors=8, llm_calls=5),
        history=[
            UserMessageItem(text="first"),
            AssistantMessageItem(
                tool_calls=[RawToolCall(call_id="c1", name="get_user", arguments="{}")]
            ),
            ToolResultItem(call_id="c1", tool="get_user", content="ok"),
            AssistantMessageItem(
                tool_calls=[RawToolCall(call_id="c2", name="respond_to_user", arguments="{}")]
            ),
            ToolResultItem(call_id="c2", tool="respond_to_user", content="delivered"),
            UserMessageItem(text=long_message),
        ],
    )
    machine, llm, _, _ = _build([])

    result = machine.step(state, CustomerSaid(text=long_message))

    assert isinstance(result, CallTool)
    summary = result.arguments["summary"]
    assert len(summary) == 2000
    assert (
        "Domain: airline. Steps: 5. Tool calls: 1. Environment errors: 8. Model calls: 5."
        in summary
    )
    assert summary.endswith("x")
    assert llm.requests == []


def test_llm_unavailable_becomes_fail_llm_unavailable() -> None:
    """FR-R13: LLMUnavailable from the port turns into a Fail without mutating history."""
    state = _state()
    machine, llm, trace, _ = _build([LLMUnavailable("provider down")])

    result = machine.step(state, CustomerSaid(text="hello"))

    assert result == Fail(error_type="llm_unavailable", detail="provider down")
    assert llm.requests and len(llm.requests) == 1
    assert state.step == 1
    assert [type(item) for item in state.history] == [UserMessageItem]
    # A failed port call is not counted: usage only records completed calls.
    assert state.counters.llm_calls == 0
    assert state.usage.llm_calls == 0
    assert _events(trace, "llm.completed") == []
    assert _types(trace) == ["observation.received", "error.raised"]
    assert _events(trace, "error.raised")[0].payload == {
        "error_type": "llm_unavailable",
        "detail": "provider down",
    }


def test_llm_unavailable_during_resume_returns_fail() -> None:
    """FR-R13: LLMUnavailable while continuing after a decision also becomes a Fail."""
    state = _state(
        phase=Phase.AWAITING_APPROVAL,
        pending=ToolCallProposal(
            call_id="upd", tool="update_user", arguments={"user_id": "u1", "name": "Ada"}
        ),
        pending_approval_id="apr_1",
    )
    machine, _, _, _ = _build(
        [LLMUnavailable("gone")],
        approvals=RecordingApprovals(),
    )

    result = machine.resume(state, ApprovalDecision(type="rejected", approval_id="apr_1"))

    assert result == Fail(error_type="llm_unavailable", detail="gone")
    assert state.phase == Phase.RUNNING
    assert state.pending is None
    assert state.pending_approval_id is None
    assert state.counters.llm_calls == 0


def test_usage_aggregates_across_internal_calls_of_one_message() -> None:
    """FR-R1, FR-R7: the emitted message carries the summed usage of all calls in that turn."""
    state = _state()
    invalid = call("get_user", {"user_id": "u1"}, call_id="bad")
    valid = LLMReply(
        tool_calls=[
            RawToolCall(
                call_id="good",
                name="get_user",
                arguments=json.dumps({"thought": "Read.", "user_id": "u1"}),
            )
        ],
        usage=Usage(
            input_tokens=20, output_tokens=5, cached_tokens=3, cost_usd=0.5, latency_ms=100
        ),
    )
    machine, _llm, trace, _ = _build(
        [
            LLMReply(
                tool_calls=invalid.tool_calls,
                usage=Usage(
                    input_tokens=10, output_tokens=2, cached_tokens=0, cost_usd=0.25, latency_ms=50
                ),
            ),
            valid,
        ]
    )

    result = machine.step(state, CustomerSaid(text="hi"))

    assert isinstance(result, CallTool)
    assert result.usage == Usage(
        llm_calls=2,
        input_tokens=30,
        output_tokens=7,
        cached_tokens=3,
        cost_usd=0.75,
        latency_ms=150,
    )
    assert state.usage == result.usage
    completions = _events(trace, "llm.completed")
    assert [e.payload["stage"] for e in completions] == ["single", "single"]
    assert completions[0].payload["input_tokens"] == 10
    assert completions[0].payload["cost_usd"] == 0.25
    assert completions[1].payload["output_tokens"] == 5
    assert _events(trace, "llm.retried") == []


def test_unknown_usage_cost_stays_none() -> None:
    """FR-R7: unknown call cost propagates as None instead of being reported as zero."""
    state = _state()
    machine, _, trace, _ = _build(
        [say("hi", usage=Usage(input_tokens=1, output_tokens=1, cost_usd=None, latency_ms=5))]
    )

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    assert result.usage.cost_usd is None
    assert state.usage.cost_usd is None
    assert _events(trace, "llm.completed")[0].payload["cost_usd"] is None


def test_finish_reason_and_retries_are_traced() -> None:
    """FR-R7: llm.completed carries finish_reason and retries from the model adapter."""
    state = _state()
    machine, _, trace, _ = _build(
        [LLMReply(content="Hi", finish_reason="stop", retries=2, usage=Usage(input_tokens=1))]
    )

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    payload = _events(trace, "llm.completed")[0].payload
    assert payload["finish_reason"] == "stop"
    assert payload["retries"] == 2
    assert payload["model"] == "test-model"


def test_respond_with_fenced_arguments_and_unknown_tool_fields_rejected() -> None:
    """FR-R6: respond_to_user also validates its schema strictly."""
    state = _state()
    machine, llm, _, _ = _build(
        [
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="r1",
                        name="respond_to_user",
                        arguments=json.dumps({"thought": "Reply.", "message": "hi", "x": 1}),
                    )
                ]
            ),
            LLMReply(
                tool_calls=[
                    RawToolCall(
                        call_id="r2",
                        name="respond_to_user",
                        arguments=json.dumps({"thought": "Reply.", "message": "hello"}),
                    )
                ]
            ),
        ]
    )

    result = machine.step(state, CustomerSaid(text="hello"))

    assert isinstance(result, Respond)
    assert result.message == "hello"
    feedbacks = [item.text for item in state.history if isinstance(item, FeedbackItem)]
    assert feedbacks == [
        "The call to 'respond_to_user' was rejected before reaching any tool: "
        "x: unknown property. "
        "Call exactly one allowed tool with valid arguments. "
        "Allowed tools: get_user, respond_to_user, transfer_to_human_agents, update_user."
    ]
    assert len(llm.requests) == 2


def test_respond_to_user_with_explicit_thought_is_traced_and_not_in_message() -> None:
    """FR-R3: explicit thought on respond_to_user is traced and stripped from the arguments."""
    state = _state()
    machine, _, trace, _ = _build(
        [
            call(
                "respond_to_user",
                {"message": "Your refund is processed.", "thought": "Tell them."},
                call_id="r1",
            )
        ]
    )

    result = machine.step(state, CustomerSaid(text="refund?"))

    assert isinstance(result, Respond)
    assert result.message == "Your refund is processed."
    assert _events(trace, "react.thought")[0].payload == {
        "call_id": "r1",
        "tool": "respond_to_user",
        "thought": "Tell them.",
    }
    proposed = _events(trace, "action.proposed")[0].payload
    assert proposed["arguments"] == {"message": "Your refund is processed."}
    assert proposed["thought"] == "Tell them."
    assistant = state.history[-2]
    assert assistant.thought == "Tell them."
    assert assistant.tool_calls[0].name == "respond_to_user"
