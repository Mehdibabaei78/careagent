"""Deterministic replay of a recorded trace against the core (FR-O8, T2.6).

Replay rebuilds the agent state, prompt set and machine settings from
``session.started``, feeds the recorded observations back through
``ReActMachine`` and answers every model call and guardrail check with what the
trace recorded. The emissions the machine produces (``action.emitted``,
``message.emitted``, ``error.raised``) must match the trace in order; the first
difference raises ``ReplayError`` naming the step and both sides. Only traces
recorded with ``trace.redact_pii=false`` can be replayed, because replay needs
the original message content. Nothing here imports tau2 or typer.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import TypeAdapter, ValidationError

from careagent.core.errors import (
    CareAgentError,
    GuardEvaluationError,
    LLMUnavailable,
    SchemaValidationError,
)
from careagent.core.machine import ReActMachine
from careagent.core.models import (
    AgentState,
    ApprovalOutcome,
    ApprovalRequest,
    AwaitApproval,
    CallTool,
    CustomerSaid,
    Fail,
    GuardVerdict,
    LLMReply,
    LLMRequest,
    RawToolCall,
    StepResult,
    ToolCallProposal,
    ToolReturned,
    ToolSpec,
    TraceEvent,
    Usage,
    canonical_json,
)
from careagent.core.ports import NoApprovalPolicy, SystemClock
from careagent.core.prompts import RESPOND_TOOL_NAME, PromptSet
from careagent.trace.events import TraceRecord
from careagent.trace.reader import read_records


class ReplayError(CareAgentError):
    """A trace cannot be replayed, or replay diverged from the recorded run."""


@dataclass(frozen=True)
class ReplayReport:
    """Outcome of a successful replay."""

    session_id: str
    path: Path
    steps: int
    emissions: int
    observations: int
    prompt_version: str


def _emission_fingerprint(event_type: str, payload: Mapping[str, Any]) -> tuple[object, ...] | None:
    """Return the comparable identity of an emitted event, or None if it is not one."""
    if event_type == "action.emitted":
        arguments = payload.get("arguments")
        return (
            "action",
            str(payload.get("tool", "")),
            canonical_json(arguments if isinstance(arguments, Mapping) else {}),
            str(payload.get("origin", "")),
        )
    if event_type == "message.emitted":
        return (
            "message",
            str(payload.get("message", "")),
            bool(payload.get("end_session", False)),
        )
    if event_type == "error.raised":
        return ("error", str(payload.get("error_type", "")))
    return None


@dataclass(frozen=True)
class _ExpectedEmission:
    step: int
    seq: int
    fingerprint: tuple[object, ...]


def _expected_emissions(records: Sequence[TraceRecord]) -> list[_ExpectedEmission]:
    expected: list[_ExpectedEmission] = []
    for record in records:
        fingerprint = _emission_fingerprint(record.type, record.payload)
        if fingerprint is not None:
            expected.append(_ExpectedEmission(record.step, record.seq, fingerprint))
    return expected


@dataclass(frozen=True)
class _RecordedObservation:
    kind: str
    step: int
    seq: int
    text: str = ""
    tool: str = ""
    content: str = ""
    is_error: bool = False


def _recorded_observations(records: Sequence[TraceRecord]) -> list[_RecordedObservation]:
    observations: list[_RecordedObservation] = []
    for record in records:
        if record.type != "observation.received":
            continue
        payload = record.payload
        kind = payload.get("observation")
        if kind == "customer_said":
            text = payload.get("text")
            if not isinstance(text, str):
                raise ReplayError(f"observation.received at seq {record.seq} has no customer text")
            observations.append(
                _RecordedObservation(kind=kind, step=record.step, seq=record.seq, text=text)
            )
        elif kind == "tool_returned":
            content = payload.get("content")
            tool = payload.get("tool")
            if not isinstance(content, str) or not isinstance(tool, str):
                raise ReplayError(
                    f"observation.received at seq {record.seq} has no tool result content"
                )
            observations.append(
                _RecordedObservation(
                    kind=kind,
                    step=record.step,
                    seq=record.seq,
                    tool=tool,
                    content=content,
                    is_error=bool(payload.get("is_error", False)),
                )
            )
        else:
            raise ReplayError(f"observation.received at seq {record.seq} has unknown kind {kind!r}")
    return observations


class _CollectingTrace:
    """In-memory trace sink used while replaying."""

    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def emit(self, event: TraceEvent) -> None:
        self.events.append(event)


def _payload_int(payload: Mapping[str, Any], key: str, seq: int) -> int:
    value = payload.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReplayError(f"llm.completed at seq {seq} has a non-integer {key!r}: {value!r}")
    return value


def _payload_cost(payload: Mapping[str, Any], seq: int) -> float | None:
    value = payload.get("cost_usd")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReplayError(f"llm.completed at seq {seq} has a non-numeric 'cost_usd': {value!r}")
    return float(value)


def _reply_from_record(record: TraceRecord) -> LLMReply:
    payload = record.payload
    if "content" not in payload or "tool_calls" not in payload:
        raise ReplayError(
            f"llm.completed at seq {record.seq} was recorded without message content; "
            "replay needs content and tool_calls"
        )
    content = payload.get("content")
    if content is not None and not isinstance(content, str):
        raise ReplayError(f"llm.completed at seq {record.seq} has non-string content: {content!r}")
    raw_calls = payload.get("tool_calls")
    if not isinstance(raw_calls, list):
        raise ReplayError(
            f"llm.completed at seq {record.seq} has non-list tool_calls: {raw_calls!r}"
        )
    calls: list[RawToolCall] = []
    for item in raw_calls:
        try:
            calls.append(RawToolCall.model_validate(item))
        except ValidationError as exc:
            raise ReplayError(
                f"llm.completed at seq {record.seq} has an invalid tool call: {exc}"
            ) from exc
    finish_reason = payload.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        finish_reason = str(finish_reason)
    usage = Usage(
        llm_calls=1,
        input_tokens=_payload_int(payload, "input_tokens", record.seq),
        output_tokens=_payload_int(payload, "output_tokens", record.seq),
        cached_tokens=_payload_int(payload, "cached_tokens", record.seq),
        cost_usd=_payload_cost(payload, record.seq),
        latency_ms=_payload_int(payload, "latency_ms", record.seq),
    )
    return LLMReply(
        content=content,
        tool_calls=calls,
        usage=usage,
        finish_reason=finish_reason,
        retries=_payload_int(payload, "retries", record.seq),
    )


def _recorded_replies(records: Sequence[TraceRecord]) -> dict[int, list[LLMReply]]:
    replies: dict[int, list[LLMReply]] = {}
    for record in records:
        if record.type == "llm.completed":
            replies.setdefault(record.step, []).append(_reply_from_record(record))
    return replies


class _RecordedLLM:
    """Serves recorded model replies in order, one queue per step."""

    def __init__(self, replies: Mapping[int, Sequence[LLMReply]]) -> None:
        self._replies: dict[int, deque[LLMReply]] = {
            step: deque(items) for step, items in replies.items()
        }
        self._used: dict[int, int] = {}

    def complete(self, request: LLMRequest) -> LLMReply:
        queue = self._replies.get(request.step)
        if not queue:
            used = self._used.get(request.step, 0)
            raise LLMUnavailable(
                f"no recorded model reply for step {request.step} call #{used + 1}"
            )
        self._used[request.step] = self._used.get(request.step, 0) + 1
        return queue.popleft()


_VERDICT_ADAPTER: TypeAdapter[GuardVerdict] = TypeAdapter(GuardVerdict)


class _RecordedVerdicts:
    """Serves recorded guardrail verdicts in order, one queue per step and stage."""

    def __init__(
        self, entries: Mapping[tuple[int, str], Sequence[tuple[str, GuardVerdict]]]
    ) -> None:
        self._entries: dict[tuple[int, str], deque[tuple[str, GuardVerdict]]] = {
            key: deque(value) for key, value in entries.items()
        }

    def take(self, step: int, stage: str, tool: str) -> GuardVerdict:
        queue = self._entries.get((step, stage))
        if not queue:
            raise GuardEvaluationError(
                f"no recorded {stage} guardrail verdict for step {step} tool {tool!r}"
            )
        recorded_tool, verdict = queue.popleft()
        if recorded_tool != tool:
            raise GuardEvaluationError(
                f"guardrail verdict mismatch at step {step}: "
                f"recorded tool {recorded_tool!r}, got {tool!r}"
            )
        return verdict


def _recorded_verdicts(
    records: Sequence[TraceRecord],
) -> dict[tuple[int, str], list[tuple[str, GuardVerdict]]]:
    entries: dict[tuple[int, str], list[tuple[str, GuardVerdict]]] = {}
    for record in records:
        if record.type != "guardrail.evaluated":
            continue
        payload = record.payload
        stage = payload.get("stage")
        tool = payload.get("tool")
        if stage not in ("action", "output") or not isinstance(tool, str):
            raise ReplayError(
                f"guardrail.evaluated at seq {record.seq} has an invalid stage or tool"
            )
        try:
            verdict = _VERDICT_ADAPTER.validate_python(payload.get("verdict"))
        except ValidationError as exc:
            raise ReplayError(
                f"guardrail.evaluated at seq {record.seq} has an invalid verdict: {exc}"
            ) from exc
        entries.setdefault((record.step, stage), []).append((tool, verdict))
    return entries


class _RecordedActionGuard:
    """Guard that answers every action evaluation with the recorded verdict."""

    def __init__(self, verdicts: _RecordedVerdicts) -> None:
        self._verdicts = verdicts

    def evaluate(self, proposal: ToolCallProposal, state: AgentState) -> GuardVerdict:
        return self._verdicts.take(state.step, "action", proposal.tool)


class _RecordedOutputGuard:
    """Output guard that answers every message evaluation with the recorded verdict."""

    def __init__(self, verdicts: _RecordedVerdicts) -> None:
        self._verdicts = verdicts

    def evaluate(self, message: str, state: AgentState) -> GuardVerdict:
        del message
        return self._verdicts.take(state.step, "output", RESPOND_TOOL_NAME)


class _ReplayApprovals:
    """Approval port that refuses every request; HITL traces are not replayed."""

    def request(self, req: ApprovalRequest) -> ApprovalOutcome:
        raise ReplayError(
            f"HITL replay is not supported (approval requested for {req.tool!r} at step {req.step})"
        )

    def consume(self, approval_id: str, action_hash: str) -> None:
        del action_hash
        raise ReplayError(f"HITL replay is not supported (consume {approval_id!r})")


def _started_payload(records: Sequence[TraceRecord]) -> Mapping[str, Any]:
    for record in records:
        if record.type == "session.started":
            return record.payload
    raise ReplayError("trace has no session.started event; cannot rebuild the session")


def _build_state(started: Mapping[str, Any]) -> AgentState:
    raw = started.get("state")
    if not isinstance(raw, str):
        raise ReplayError("session.started has no serialized agent state")
    try:
        return AgentState.from_json(raw)
    except (ValidationError, ValueError) as exc:
        raise ReplayError(f"session.started carries an invalid agent state: {exc}") from exc


def _build_prompt_set(started: Mapping[str, Any]) -> PromptSet:
    prompts = started.get("prompts")
    if not isinstance(prompts, Mapping):
        raise ReplayError("session.started has no prompts record")
    policy = prompts.get("policy")
    raw_tools = prompts.get("tools")
    if not isinstance(policy, str) or not isinstance(raw_tools, list):
        raise ReplayError("session.started prompts must carry a policy string and a tool list")
    try:
        tools = [ToolSpec.model_validate(item) for item in raw_tools]
        prompt_set = PromptSet(policy=policy, tools=tools)
    except (ValidationError, SchemaValidationError) as exc:
        raise ReplayError(f"session.started carries invalid prompts: {exc}") from exc
    recorded_version = started.get("prompt_version")
    if recorded_version != prompt_set.version:
        raise ReplayError(
            f"prompt version mismatch: trace recorded {recorded_version!r}, "
            f"this build uses {prompt_set.version!r}"
        )
    if "version" in prompts and prompts.get("version") != prompt_set.version:
        raise ReplayError(
            f"prompt version mismatch: trace prompt set says {prompts.get('version')!r}, "
            f"this build uses {prompt_set.version!r}"
        )
    return prompt_set


@dataclass(frozen=True)
class _Settings:
    model: str
    react_mode: Literal["single_call", "two_call"]
    tool_choice: str
    llm_args: dict[str, Any]
    internal_iterations: int
    env_errors_before_transfer: int
    approval_timeout_seconds: int


def _build_settings(started: Mapping[str, Any]) -> _Settings:
    model = started.get("model")
    if not isinstance(model, str) or not model:
        raise ReplayError(f"session.started has an invalid model: {model!r}")
    raw_mode = started.get("react_mode", "single_call")
    if raw_mode == "single_call":
        react_mode: Literal["single_call", "two_call"] = "single_call"
    elif raw_mode == "two_call":
        react_mode = "two_call"
    else:
        raise ReplayError(f"session.started has an invalid react_mode: {raw_mode!r}")
    tool_choice = started.get("tool_choice", "required")
    if not isinstance(tool_choice, str):
        raise ReplayError(f"session.started has an invalid tool_choice: {tool_choice!r}")
    raw_args = started.get("llm_args", {})
    if not isinstance(raw_args, Mapping):
        raise ReplayError(f"session.started has invalid llm_args: {raw_args!r}")
    llm_args = {str(key): value for key, value in raw_args.items()}
    raw_limits = started.get("limits", {})
    if not isinstance(raw_limits, Mapping):
        raise ReplayError(f"session.started has invalid limits: {raw_limits!r}")

    def limit(key: str, default: int) -> int:
        value = raw_limits.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ReplayError(f"session.started has an invalid limit {key!r}: {value!r}")
        return value

    return _Settings(
        model=model,
        react_mode=react_mode,
        tool_choice=tool_choice,
        llm_args=llm_args,
        internal_iterations=limit("internal_iterations", 6),
        env_errors_before_transfer=limit("env_errors_before_transfer", 8),
        approval_timeout_seconds=limit("approval_timeout_seconds", 900),
    )


def _describe_fingerprint(fingerprint: tuple[object, ...]) -> str:
    kind = fingerprint[0]
    if kind == "action":
        return f"action {fingerprint[1]!r} arguments={fingerprint[2]!r} origin={fingerprint[3]!r}"
    if kind == "message":
        return f"message end_session={fingerprint[2]!r} text={fingerprint[1]!r}"
    return f"error {fingerprint[1]!r}"


def _compare_emissions(
    events: Sequence[TraceEvent],
    start: int,
    expected: Sequence[_ExpectedEmission],
    cursor: int,
) -> int:
    """Compare newly emitted events with the expected emissions from ``cursor`` on."""
    for event in events[start:]:
        fingerprint = _emission_fingerprint(event.type, event.payload)
        if fingerprint is None:
            continue
        if cursor >= len(expected):
            raise ReplayError(
                f"step {event.step}: replay emitted an extra {_describe_fingerprint(fingerprint)}"
            )
        want = expected[cursor]
        if fingerprint != want.fingerprint:
            raise ReplayError(
                f"step {want.step}: replay diverged at seq {want.seq}: "
                f"expected {_describe_fingerprint(want.fingerprint)}, "
                f"got {_describe_fingerprint(fingerprint)}"
            )
        cursor += 1
    return cursor


def replay_trace(path: str | Path) -> ReplayReport:
    """Re-execute a recorded trace and fail on the first divergent emission."""
    trace_path = Path(path)
    records = read_records(trace_path)
    if not records:
        raise ReplayError(f"{trace_path}: trace file is empty")
    records.sort(key=lambda record: record.seq)
    started = _started_payload(records)
    state = _build_state(started)
    session_id = state.session_id
    if started.get("redacted") is not False:
        raise ReplayError(
            f"{session_id}: cannot replay this trace because it is redacted or does not record "
            "its redaction state; replay needs an unredacted trace recorded with "
            "trace.redact_pii=false"
        )
    first_approval = next(
        (record for record in records if record.type.startswith("approval.")), None
    )
    if first_approval is not None:
        raise ReplayError(
            f"{session_id}: HITL replay is not supported "
            f"(trace contains {first_approval.type} at seq {first_approval.seq})"
        )
    prompts = _build_prompt_set(started)
    settings = _build_settings(started)
    verdicts = _RecordedVerdicts(_recorded_verdicts(records))
    sink = _CollectingTrace()
    machine = ReActMachine(
        prompts=prompts,
        llm=_RecordedLLM(_recorded_replies(records)),
        guard=_RecordedActionGuard(verdicts),
        output_guard=_RecordedOutputGuard(verdicts),
        approvals=_ReplayApprovals(),
        approval_policy=NoApprovalPolicy(),
        trace=sink,
        clock=SystemClock(),
        model=settings.model,
        react_mode=settings.react_mode,
        llm_args=settings.llm_args,
        tool_choice=settings.tool_choice,
        internal_iterations=settings.internal_iterations,
        env_errors_before_transfer=settings.env_errors_before_transfer,
        approval_timeout_seconds=settings.approval_timeout_seconds,
        llm_calls_per_session=10**9,
        minutes_per_session=10**9,
        usd_per_session=1e18,
    )
    expected = _expected_emissions(records)
    observations = _recorded_observations(records)
    if not observations:
        raise ReplayError(f"{session_id}: trace has no recorded observations")
    if observations[0].kind != "customer_said":
        raise ReplayError(
            f"{session_id}: replay must start with a customer_said observation, "
            f"got {observations[0].kind!r} at seq {observations[0].seq}"
        )
    return _drive_replay(trace_path, state, machine, observations, expected, sink)


def _drive_replay(
    trace_path: Path,
    state: AgentState,
    machine: ReActMachine,
    observations: Sequence[_RecordedObservation],
    expected: Sequence[_ExpectedEmission],
    sink: _CollectingTrace,
) -> ReplayReport:
    """Feed the recorded observations through the machine and compare emissions."""
    session_id = state.session_id
    event_cursor = 0
    emission_cursor = 0
    observation_index = 1

    def run_step(observation: CustomerSaid | ToolReturned) -> StepResult:
        nonlocal event_cursor, emission_cursor
        try:
            result = machine.step(state, observation)
        except ReplayError:
            raise
        except Exception as exc:
            raise ReplayError(f"{session_id}: replay raised at step {state.step}: {exc}") from exc
        emission_cursor = _compare_emissions(sink.events, event_cursor, expected, emission_cursor)
        event_cursor = len(sink.events)
        return result

    result = run_step(CustomerSaid(text=observations[0].text))
    while True:
        if isinstance(result, CallTool):
            if observation_index >= len(observations):
                raise ReplayError(
                    f"{session_id}: replay emitted action {result.tool!r} at step "
                    f"{state.step}, but the trace has no tool result for it"
                )
            recorded = observations[observation_index]
            if recorded.kind != "tool_returned":
                raise ReplayError(
                    f"{session_id}: replay emitted action {result.tool!r} at step "
                    f"{state.step}, but the trace next has {recorded.kind!r} at seq "
                    f"{recorded.seq} instead of a tool result"
                )
            if recorded.tool != result.tool:
                raise ReplayError(
                    f"{session_id}: replay emitted action {result.tool!r} at step "
                    f"{state.step}, but the trace recorded a tool result for "
                    f"{recorded.tool!r} at seq {recorded.seq}"
                )
            observation_index += 1
            result = run_step(
                ToolReturned(
                    call_id=result.call_id,
                    content=recorded.content,
                    is_error=recorded.is_error,
                )
            )
            continue
        if isinstance(result, AwaitApproval):
            raise ReplayError(
                f"{session_id}: replay reached an approval wait at step {state.step}; "
                "HITL replay is not supported"
            )
        if isinstance(result, Fail):
            break
        if result.end_session:
            break
        if observation_index < len(observations):
            recorded = observations[observation_index]
            if recorded.kind != "customer_said":
                raise ReplayError(
                    f"{session_id}: replay answered at step {state.step}, but the trace "
                    f"next has {recorded.kind!r} at seq {recorded.seq} instead of "
                    "customer_said"
                )
            observation_index += 1
            result = run_step(CustomerSaid(text=recorded.text))
            continue
        break
    if observation_index < len(observations):
        leftover = observations[observation_index]
        raise ReplayError(
            f"{session_id}: replay ended with {len(observations) - observation_index} "
            f"unconsumed recorded observation(s), starting at seq {leftover.seq}"
        )
    if emission_cursor < len(expected):
        want = expected[emission_cursor]
        raise ReplayError(
            f"{session_id}: replay ended before emitting the recorded "
            f"{_describe_fingerprint(want.fingerprint)} at seq {want.seq} "
            f"(step {want.step})"
        )
    return ReplayReport(
        session_id=session_id,
        path=trace_path,
        steps=state.step,
        emissions=len(expected),
        observations=len(observations),
        prompt_version=machine.prompts.version,
    )
