"""The ReAct machine: observations in, one driver action out (FR-R1..FR-R14).

The machine never executes tools. It turns one observation (``step``) or one
human decision (``resume``) into a single ``StepResult``: ``Respond``,
``CallTool``, ``AwaitApproval`` or ``Fail``. ``thought`` is kept in the private
history and the trace only and never leaves the agent.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Literal

from careagent.core.errors import GuardEvaluationError, LLMUnavailable
from careagent.core.history import (
    assistant_tool_item,
    check_history,
    delivered_result,
    detect_injection,
    respond_item,
    sanitize_customer_text,
    to_provider_messages,
)
from careagent.core.models import (
    AgentState,
    Allow,
    ApprovalDecision,
    ApprovalPending,
    ApprovalRequest,
    ApprovalShadowed,
    AssistantMessageItem,
    AwaitApproval,
    Block,
    CallTool,
    CustomerSaid,
    Fail,
    FeedbackItem,
    LLMReply,
    LLMRequest,
    NeedEvidence,
    Observation,
    Phase,
    RawToolCall,
    Respond,
    StepResult,
    ToolCallProposal,
    ToolKind,
    ToolResultItem,
    ToolReturned,
    TraceEvent,
    Usage,
    UserMessageItem,
    canonical_json,
)
from careagent.core.ports import (
    ApprovalPolicyPort,
    ApprovalPort,
    Clock,
    GuardPort,
    HandoffPort,
    LLMPort,
    OutputGuardPort,
    StateStorePort,
    TracePort,
)
from careagent.core.prompts import (
    ACT_INSTRUCTION,
    RESPOND_TOOL_NAME,
    THINK_INSTRUCTION,
    TRANSFER_MESSAGE,
    PromptSet,
)

FALLBACK_MESSAGE = (
    "I'm sorry, I couldn't complete that request. Could you please rephrase what you need?"
)

_REJECTED_DEFAULT_REASON = "rejected by the reviewer"
_EXPIRED_DEFAULT_REASON = "approval request expired"


def action_hash(session_id: str, tool: str, arguments: Mapping[str, Any]) -> str:
    """Stable hash binding an approval to one action of one session (FR-H5)."""
    payload = canonical_json({"session_id": session_id, "tool": tool, "arguments": dict(arguments)})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


# ---------------------------------------------------------------------------
# JSON schema validation for model arguments (the subset tau-bench uses)
# ---------------------------------------------------------------------------


def validate_arguments(schema: Mapping[str, Any], value: Any) -> list[str]:
    """Return human-readable validation errors for ``value`` against ``schema``."""
    errors: list[str] = []
    _validate_node(schema, schema, value, "", errors)
    return errors


def _validate_node(
    root: Mapping[str, Any],
    node: Mapping[str, Any],
    value: Any,
    path: str,
    errors: list[str],
) -> None:
    if "$ref" in node:
        ref = node["$ref"]
        target = _resolve_ref(root, ref) if isinstance(ref, str) else None
        if target is None:
            _fail(errors, path, f"unresolved schema reference {ref!r}")
            return
        _validate_node(root, target, value, path, errors)
        return
    alternatives = node.get("anyOf")
    if isinstance(alternatives, list):
        for option in alternatives:
            if isinstance(option, Mapping):
                probe: list[str] = []
                _validate_node(root, option, value, path, probe)
                if not probe:
                    return
        names = ", ".join(
            _describe(option) for option in alternatives if isinstance(option, Mapping)
        )
        _fail(errors, path, f"value matches none of the alternatives ({names})")
        return
    enum = node.get("enum")
    if isinstance(enum, list) and not any(_json_equal(value, option) for option in enum):
        allowed = ", ".join(str(option) for option in enum)
        _fail(errors, path, f"must be one of {allowed}; got {_json_type(value)}")
        return
    type_spec = node.get("type")
    if type_spec is not None and not _type_matches(type_spec, value):
        _fail(errors, path, f"expected {_type_label(type_spec)}, got {_json_type(value)}")
        return
    if isinstance(value, Mapping):
        _validate_object(root, node, value, path, errors)
    elif isinstance(value, list):
        items = node.get("items")
        if isinstance(items, Mapping):
            for index, element in enumerate(value):
                _validate_node(root, items, element, f"{path}[{index}]", errors)


def _validate_object(
    root: Mapping[str, Any],
    node: Mapping[str, Any],
    value: Mapping[str, Any],
    path: str,
    errors: list[str],
) -> None:
    properties = node.get("properties")
    props: Mapping[str, Any] = properties if isinstance(properties, Mapping) else {}
    required = node.get("required")
    if isinstance(required, list):
        for key in required:
            if isinstance(key, str) and key not in value:
                _fail(errors, _join(path, key), "required property is missing")
    additional = node.get("additionalProperties", True)
    for key, child in value.items():
        child_path = _join(path, str(key))
        if key in props and isinstance(props[key], Mapping):
            _validate_node(root, props[key], child, child_path, errors)
        elif additional is False:
            _fail(errors, child_path, "unknown property")
        elif isinstance(additional, Mapping):
            _validate_node(root, additional, child, child_path, errors)


def _resolve_ref(root: Mapping[str, Any], ref: str) -> Mapping[str, Any] | None:
    if not ref.startswith("#/"):
        return None
    node: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, Mapping) else None


def _type_matches(spec: Any, value: Any) -> bool:
    if isinstance(spec, list):
        return any(_type_matches(option, value) for option in spec)
    if spec == "string":
        return isinstance(value, str)
    if spec == "integer":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return math.isfinite(value) and float(value).is_integer()
    if spec == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if spec == "boolean":
        return isinstance(value, bool)
    if spec == "object":
        return isinstance(value, Mapping)
    if spec == "array":
        return isinstance(value, list)
    if spec == "null":
        return value is None
    return True


def _type_label(spec: Any) -> str:
    if isinstance(spec, list):
        return " or ".join(str(item) for item in spec)
    return str(spec)


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_json_equal(left[k], right[k]) for k in left)
    return bool(type(left) is type(right) and left == right)


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _fail(errors: list[str], path: str, message: str) -> None:
    errors.append(f"{path or 'arguments'}: {message}")


def _describe(node: Mapping[str, Any]) -> str:
    ref = node.get("$ref")
    if isinstance(ref, str):
        return ref.rsplit("/", 1)[-1]
    if "type" in node:
        return _type_label(node["type"])
    return "any"


# ---------------------------------------------------------------------------
# Internal control flow
# ---------------------------------------------------------------------------


@dataclass
class _Turn:
    usage: Usage = field(default_factory=Usage)
    iterations: int = 0


class _Fallback(Exception):
    """End the step with the neutral apology, or transfer on the second time."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


class _IterationLimit(_Fallback):
    """The step used all its allowed model calls (FR-R7)."""

    def __init__(self, detail: str) -> None:
        super().__init__("iteration_limit", detail)


class _ForceTransfer(Exception):
    """Transfer to a human without any model call (FR-R7, FR-R9)."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


# ---------------------------------------------------------------------------
# The machine
# ---------------------------------------------------------------------------


class ReActMachine:
    """Deterministic ReAct loop; tools are executed by the driver, never here."""

    def __init__(
        self,
        *,
        prompts: PromptSet,
        llm: LLMPort,
        guard: GuardPort,
        output_guard: OutputGuardPort,
        approvals: ApprovalPort,
        approval_policy: ApprovalPolicyPort,
        trace: TracePort,
        clock: Clock,
        model: str,
        react_mode: Literal["single_call", "two_call"] = "single_call",
        llm_args: Mapping[str, Any] | None = None,
        tool_choice: str = "required",
        internal_iterations: int = 6,
        env_errors_before_transfer: int = 8,
        approval_timeout_seconds: int = 900,
        llm_calls_per_session: int = 60,
        minutes_per_session: int = 15,
        usd_per_session: float = 1.0,
        handoff: HandoffPort | None = None,
        state_store: StateStorePort | None = None,
    ) -> None:
        self.prompts = prompts
        self.llm = llm
        self.guard = guard
        self.output_guard = output_guard
        self.approvals = approvals
        self.approval_policy = approval_policy
        self.trace = trace
        self.clock = clock
        self.model = model
        self.react_mode = react_mode
        self.llm_args: dict[str, Any] = dict(llm_args) if llm_args else {}
        self.tool_choice = tool_choice
        self.internal_iterations = internal_iterations
        self.env_errors_before_transfer = env_errors_before_transfer
        self.approval_timeout_seconds = approval_timeout_seconds
        self.llm_calls_per_session = llm_calls_per_session
        self.minutes_per_session = minutes_per_session
        self.usd_per_session = usd_per_session
        self.handoff = handoff
        self.state_store = state_store

    # -- public API ---------------------------------------------------------

    def step(self, state: AgentState, observation: Observation) -> StepResult:
        """Advance the session by one observation (FR-R1)."""
        if state.phase in (Phase.AWAITING_APPROVAL, Phase.ENDED):
            return self._fail(
                state, "invalid_phase", f"cannot step while phase is {state.phase.value!r}"
            )
        if isinstance(observation, CustomerSaid):
            return self._step_customer(state, observation)
        return self._step_tool_returned(state, observation)

    def resume(self, state: AgentState, decision: ApprovalDecision) -> StepResult:
        """Continue a paused session after a human decision (FR-H4)."""
        result = self._resume_impl(state, decision)
        self._persist_state(state)
        return result

    def _resume_impl(self, state: AgentState, decision: ApprovalDecision) -> StepResult:
        if state.phase != Phase.AWAITING_APPROVAL:
            return self._fail(
                state, "invalid_phase", f"cannot resume while phase is {state.phase.value!r}"
            )
        proposal = state.pending
        approval_id = state.pending_approval_id
        if proposal is None or approval_id is None:
            return self._fail(state, "invalid_phase", "no approval is pending")
        if decision.approval_id != approval_id:
            return self._fail(
                state,
                "approval_mismatch",
                f"decision is for {decision.approval_id!r}, pending approval is {approval_id!r}",
            )
        state.pending = None
        state.pending_approval_id = None
        state.phase = Phase.RUNNING
        turn = _Turn()
        self._trace(
            state,
            "approval.decided",
            {
                "approval_id": approval_id,
                "status": decision.type,
                "arguments": decision.arguments,
                "reason": decision.reason,
            },
        )
        try:
            result = self._process_decision(state, turn, proposal, approval_id, decision)
            if result is not None:
                return result
            return self._run_loop(state, turn)
        except _Fallback as exc:
            return self._fallback(state, turn, exc)
        except _ForceTransfer as exc:
            return self._forced_transfer(state, turn, exc.reason, exc.detail)
        except LLMUnavailable as exc:
            return self._fail(state, "llm_unavailable", str(exc))
        except GuardEvaluationError as exc:
            return self._fail(state, "guard_error", str(exc))

    # -- observation ingestion ---------------------------------------------

    def _step_customer(self, state: AgentState, observation: CustomerSaid) -> StepResult:
        state.step += 1
        text = sanitize_customer_text(observation.text)
        state.history.append(UserMessageItem(text=text))
        self._trace(
            state,
            "observation.received",
            {"observation": "customer_said", "text": text},
        )
        self._flag_injection(state, text, source="customer_said")
        if state.phase == Phase.TRANSFERRING:
            state.phase = Phase.RUNNING
        return self._drive(state)

    def _step_tool_returned(self, state: AgentState, observation: ToolReturned) -> StepResult:
        pending_call = _open_call(state.history)
        if pending_call is None or pending_call.call_id != observation.call_id:
            return self._fail(
                state,
                "unexpected_tool_result",
                f"no open tool call matches the result id {observation.call_id!r}",
            )
        state.step += 1
        state.history.append(
            ToolResultItem(
                call_id=pending_call.call_id,
                tool=pending_call.name,
                content=observation.content,
                is_error=observation.is_error,
            )
        )
        if observation.is_error:
            state.counters = state.counters.model_copy(
                update={"env_errors": state.counters.env_errors + 1}
            )
        self._trace(
            state,
            "observation.received",
            {
                "observation": "tool_returned",
                "call_id": observation.call_id,
                "tool": pending_call.name,
                "is_error": observation.is_error,
                "content": observation.content,
            },
        )
        self._flag_injection(state, observation.content, source="tool_returned")
        if state.phase == Phase.TRANSFERRING:
            if observation.is_error:
                state.phase = Phase.RUNNING
            else:
                return self._finish_transfer(state)
        return self._drive(state)

    def _finish_transfer(self, state: AgentState) -> StepResult:
        """Finish a successful transfer without any model call (FR-R9)."""
        self._create_handoff(state, "transfer_to_human_agents")
        call_id = _new_call_id()
        state.history.append(respond_item(call_id=call_id, message=TRANSFER_MESSAGE, thought=None))
        state.history.append(delivered_result(call_id, RESPOND_TOOL_NAME))
        state.phase = Phase.ENDED
        self._trace(
            state,
            "message.emitted",
            {"call_id": call_id, "message": TRANSFER_MESSAGE, "end_session": True},
        )
        return Respond(message=TRANSFER_MESSAGE, usage=Usage(), end_session=True)

    # -- the loop -----------------------------------------------------------

    def _drive(self, state: AgentState) -> StepResult:
        turn = _Turn()
        try:
            return self._run_loop(state, turn)
        except _Fallback as exc:
            return self._fallback(state, turn, exc)
        except _ForceTransfer as exc:
            return self._forced_transfer(state, turn, exc.reason, exc.detail)
        except LLMUnavailable as exc:
            return self._fail(state, "llm_unavailable", str(exc))
        except GuardEvaluationError as exc:
            return self._fail(state, "guard_error", str(exc))

    def _run_loop(self, state: AgentState, turn: _Turn) -> StepResult:
        while True:
            if state.counters.env_errors >= self.env_errors_before_transfer:
                raise _ForceTransfer(
                    "env_errors",
                    f"{state.counters.env_errors} environment errors reached "
                    "the transfer threshold",
                )
            limit = self._session_limit(state)
            if limit is not None:
                raise _ForceTransfer(limit[0], limit[1])
            proposal = state.pending
            state.pending = None
            if proposal is None:
                proposal = self._next_proposal(state, turn)
            result = self._handle_proposal(state, turn, proposal)
            if result is not None:
                return result

    def _next_proposal(self, state: AgentState, turn: _Turn) -> ToolCallProposal:
        if self.react_mode == "two_call":
            return self._next_proposal_two_call(state, turn)
        return self._next_proposal_single(state, turn)

    def _next_proposal_single(self, state: AgentState, turn: _Turn) -> ToolCallProposal:
        allowed = self._allowed_names(state)
        schemas = self._tool_view(state)
        empty_retried = False
        while True:
            reply = self._complete(
                state,
                turn,
                stage="single",
                messages=to_provider_messages(state.history),
                tools=schemas,
                tool_choice=self.tool_choice,
            )
            content = (reply.content or "").strip()
            if not reply.tool_calls and not content:
                if not empty_retried:
                    empty_retried = True
                    self._trace(state, "llm.retried", {"reason": "empty_reply"})
                    continue
                raise _Fallback("empty_reply", "the model returned an empty reply twice")
            proposal = self._interpret_call(
                state,
                reply.tool_calls,
                allowed,
                content=reply.content,
                fill_thought=None,
            )
            if proposal is not None:
                return proposal

    def _next_proposal_two_call(self, state: AgentState, turn: _Turn) -> ToolCallProposal:
        allowed = self._allowed_names(state)
        schemas = self._tool_view(state)
        if turn.iterations + 2 > self.internal_iterations:
            raise _IterationLimit(
                f"a two_call turn needs two model calls; {turn.iterations} of "
                f"{self.internal_iterations} already used"
            )
        base = to_provider_messages(state.history)
        think_messages: list[dict[str, Any]] = [
            *base,
            {"role": "user", "content": THINK_INSTRUCTION},
        ]
        think_reply = self._complete(
            state,
            turn,
            stage="think",
            messages=think_messages,
            tools=[],
            tool_choice="auto",
        )
        think_text = (think_reply.content or "").strip()
        if not think_text:
            self._trace(state, "react.missing_thought", {"stage": "think"})
        act_messages: list[dict[str, Any]] = [
            *think_messages,
            {"role": "assistant", "content": think_text},
            {"role": "user", "content": ACT_INSTRUCTION},
        ]
        fill_thought = think_text or None
        act_reply = self._complete(
            state,
            turn,
            stage="act",
            messages=act_messages,
            tools=schemas,
            tool_choice=self.tool_choice,
        )
        content = (act_reply.content or "").strip()
        if not act_reply.tool_calls and not content:
            self._trace(state, "llm.retried", {"reason": "empty_reply", "stage": "act"})
            act_reply = self._complete(
                state,
                turn,
                stage="act",
                messages=act_messages,
                tools=schemas,
                tool_choice=self.tool_choice,
            )
            content = (act_reply.content or "").strip()
            if not act_reply.tool_calls and not content:
                raise _Fallback("empty_reply", "the model returned an empty reply twice")
        proposal = self._interpret_call(
            state,
            act_reply.tool_calls,
            allowed,
            content=act_reply.content,
            fill_thought=fill_thought,
        )
        if proposal is not None:
            return proposal
        # Invalid act call: feedback is now in history; run the turn again.
        return self._next_proposal(state, turn)

    def _complete(
        self,
        state: AgentState,
        turn: _Turn,
        *,
        stage: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str,
    ) -> LLMReply:
        if turn.iterations >= self.internal_iterations:
            raise _IterationLimit(
                f"step used {self.internal_iterations} model calls without a valid action"
            )
        turn.iterations += 1
        check_history(state.history)
        request = LLMRequest(
            model=self.model,
            system_prompt=self.prompts.system_prompt,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            args=dict(self.llm_args),
            session_id=state.session_id,
            step=state.step,
        )
        reply = self.llm.complete(request)
        usage = reply.usage.model_copy(update={"llm_calls": 1})
        turn.usage = turn.usage.plus(usage)
        state.usage = state.usage.plus(usage)
        state.counters = state.counters.model_copy(
            update={"llm_calls": state.counters.llm_calls + 1}
        )
        self._trace(
            state,
            "llm.completed",
            {
                "stage": stage,
                "model": self.model,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cached_tokens": usage.cached_tokens,
                "cost_usd": usage.cost_usd,
                "latency_ms": usage.latency_ms,
                "finish_reason": reply.finish_reason,
                "retries": reply.retries,
                "content": reply.content,
                "tool_calls": [
                    {
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                    for call in reply.tool_calls
                ],
            },
        )
        return reply

    # -- tool visibility ----------------------------------------------------

    def _allowed_names(self, state: AgentState) -> set[str]:
        if any(count >= 2 for count in state.counters.blocks_by_action.values()):
            names = {RESPOND_TOOL_NAME}
            names.update(
                tool.name for tool in self.prompts.tool_specs if tool.kind == ToolKind.TRANSFER
            )
            return names
        return set(self.prompts.injected_specs)

    def _tool_view(self, state: AgentState) -> list[dict[str, Any]]:
        allowed = self._allowed_names(state)
        return [schema for schema in self.prompts.schemas if schema["function"]["name"] in allowed]

    # -- interpreting a model reply (FR-R2..FR-R6) -------------------------

    def _interpret_call(
        self,
        state: AgentState,
        tool_calls: list[RawToolCall],
        allowed: set[str],
        *,
        content: str | None,
        fill_thought: str | None,
    ) -> ToolCallProposal | None:
        text = (content or "").strip()
        if len(tool_calls) > 1:
            kept = tool_calls[0]
            dropped = [call.name for call in tool_calls[1:]]
            self._trace(
                state,
                "react.extra_calls_dropped",
                {"kept": kept.name, "dropped": dropped, "count": len(dropped)},
            )
        if not tool_calls:
            call_id = _new_call_id()
            if not text:
                return None
            thought = fill_thought or None
            if thought is not None:
                self._trace(
                    state,
                    "react.thought",
                    {"call_id": call_id, "tool": RESPOND_TOOL_NAME, "thought": thought},
                )
            else:
                self._trace(
                    state,
                    "react.missing_thought",
                    {"call_id": call_id, "content": text},
                )
            return ToolCallProposal(
                call_id=call_id,
                tool=RESPOND_TOOL_NAME,
                arguments={"message": text},
                thought=thought,
            )

        call = tool_calls[0]
        call_id = call.call_id or _new_call_id()
        name = call.name
        if name not in allowed:
            self._record_invalid_call(
                state,
                call_id=call_id,
                name=name,
                raw_arguments=call.arguments,
                reason=f"unknown tool {name!r}",
                allowed=allowed,
            )
            return None
        try:
            parsed: Any = json.loads(call.arguments) if call.arguments.strip() else {}
        except json.JSONDecodeError as exc:
            self._record_invalid_call(
                state,
                call_id=call_id,
                name=name,
                raw_arguments=call.arguments,
                reason=f"arguments are not valid JSON ({exc.msg})",
                allowed=allowed,
            )
            return None
        if not isinstance(parsed, dict):
            self._record_invalid_call(
                state,
                call_id=call_id,
                name=name,
                raw_arguments=call.arguments,
                reason=f"arguments must be a JSON object, got {_json_type(parsed)}",
                allowed=allowed,
            )
            return None
        arguments: dict[str, Any] = dict(parsed)
        raw_thought = arguments.get("thought")
        if (raw_thought is None or raw_thought == "") and fill_thought is not None:
            arguments["thought"] = fill_thought
            raw_thought = fill_thought
        if not isinstance(raw_thought, str):
            self._record_invalid_call(
                state,
                call_id=call_id,
                name=name,
                raw_arguments=call.arguments,
                reason="the required string property 'thought' is missing",
                allowed=allowed,
            )
            return None
        thought_text = raw_thought.strip()
        if not thought_text:
            self._record_invalid_call(
                state,
                call_id=call_id,
                name=name,
                raw_arguments=call.arguments,
                reason="the required string property 'thought' must not be empty",
                allowed=allowed,
            )
            return None
        schema = self.prompts.tool_schema_for_validation(name)
        errors = validate_arguments(schema, arguments)
        if name == RESPOND_TOOL_NAME:
            message = arguments.get("message")
            if isinstance(message, str) and not message.strip():
                errors.append("message: must not be empty")
        if errors:
            self._record_invalid_call(
                state,
                call_id=call_id,
                name=name,
                raw_arguments=call.arguments,
                reason="; ".join(errors),
                allowed=allowed,
            )
            return None
        clean_arguments = {key: value for key, value in arguments.items() if key != "thought"}
        self._trace(
            state,
            "react.thought",
            {"call_id": call_id, "tool": name, "thought": raw_thought},
        )
        return ToolCallProposal(
            call_id=call_id,
            tool=name,
            arguments=clean_arguments,
            thought=raw_thought,
        )

    def _record_invalid_call(
        self,
        state: AgentState,
        *,
        call_id: str,
        name: str,
        raw_arguments: str,
        reason: str,
        allowed: set[str],
    ) -> None:
        """Turn a bad model call into internal feedback; it never reaches the tool (FR-R6)."""
        state.history.append(
            AssistantMessageItem(
                content=None,
                thought=None,
                tool_calls=[RawToolCall(call_id=call_id, name=name, arguments=raw_arguments)],
            )
        )
        state.history.append(
            ToolResultItem(
                call_id=call_id,
                tool=name,
                content=canonical_json({"status": "invalid", "error": reason}),
                is_error=True,
            )
        )
        names = ", ".join(sorted(allowed))
        state.history.append(
            FeedbackItem(
                text=(
                    f"The call to {name!r} was rejected before reaching any tool: {reason}. "
                    f"Call exactly one allowed tool with valid arguments. Allowed tools: {names}."
                )
            )
        )

    # -- acting on a proposal ----------------------------------------------

    def _handle_proposal(
        self,
        state: AgentState,
        turn: _Turn,
        proposal: ToolCallProposal,
        *,
        approved: bool = False,
        approval_id: str | None = None,
        announce: bool = True,
    ) -> StepResult | None:
        if announce:
            self._trace(
                state,
                "action.proposed",
                {
                    "call_id": proposal.call_id,
                    "tool": proposal.tool,
                    "arguments": proposal.arguments,
                    "thought": proposal.thought,
                },
            )
        if proposal.tool == RESPOND_TOOL_NAME:
            return self._handle_respond(state, turn, proposal)
        return self._handle_tool(state, turn, proposal, approved=approved, approval_id=approval_id)

    def _evaluate_output(self, state: AgentState, proposal: ToolCallProposal) -> Any:
        try:
            verdict = self.output_guard.evaluate(proposal.arguments.get("message", ""), state)
        except Exception as exc:
            raise GuardEvaluationError(f"output guard raised: {exc}") from exc
        self._trace(
            state,
            "guardrail.evaluated",
            {
                "stage": "output",
                "tool": RESPOND_TOOL_NAME,
                "action_hash": action_hash(state.session_id, RESPOND_TOOL_NAME, proposal.arguments),
                "verdict": verdict.model_dump(mode="json"),
            },
        )
        return verdict

    def _handle_respond(
        self, state: AgentState, turn: _Turn, proposal: ToolCallProposal
    ) -> StepResult | None:
        verdict = self._evaluate_output(state, proposal)
        if isinstance(verdict, Allow):
            message = str(proposal.arguments.get("message", ""))
            state.history.append(
                respond_item(call_id=proposal.call_id, message=message, thought=proposal.thought)
            )
            state.history.append(delivered_result(proposal.call_id, RESPOND_TOOL_NAME))
            self._trace(
                state,
                "message.emitted",
                {"call_id": proposal.call_id, "message": message, "end_session": False},
            )
            return Respond(message=message, usage=turn.usage, end_session=False)
        if isinstance(verdict, Block):
            self._append_block_feedback(state, proposal, verdict)
            return None
        raise GuardEvaluationError("output guard asked for tool evidence, which makes no sense")

    def _evaluate_action(self, state: AgentState, proposal: ToolCallProposal) -> Any:
        digest = action_hash(state.session_id, proposal.tool, proposal.arguments)
        try:
            verdict = self.guard.evaluate(proposal, state)
        except Exception as exc:
            raise GuardEvaluationError(f"action guard raised: {exc}") from exc
        payload: dict[str, Any] = {
            "stage": "action",
            "tool": proposal.tool,
            "action_hash": digest,
            "verdict": verdict.model_dump(mode="json"),
        }
        if isinstance(verdict, Block):
            payload["rule_id"] = verdict.rule_id
            payload["reason"] = verdict.reason
            payload["next"] = verdict.next
        if isinstance(verdict, NeedEvidence):
            payload["calls"] = [call.model_dump(mode="json") for call in verdict.calls]
        self._trace(state, "guardrail.evaluated", payload)
        return verdict

    def _handle_tool(
        self,
        state: AgentState,
        turn: _Turn,
        proposal: ToolCallProposal,
        *,
        approved: bool = False,
        approval_id: str | None = None,
    ) -> StepResult | None:
        digest = action_hash(state.session_id, proposal.tool, proposal.arguments)
        rejected = state.facts.facts.get("__rejected_actions__")
        if isinstance(rejected, list) and digest in [str(item) for item in rejected]:
            refused = Block(
                rule_id="APPROVAL-REJECTED",
                reason=(
                    "this exact action was rejected by the reviewer; "
                    "it cannot be requested again in this session"
                ),
                next=(
                    "Explain the reviewer's reason to the customer, offer an allowed "
                    "alternative, or transfer to a human agent."
                ),
            )
            self._trace(
                state,
                "guardrail.evaluated",
                {
                    "stage": "action",
                    "tool": proposal.tool,
                    "action_hash": digest,
                    "verdict": refused.model_dump(mode="json"),
                    "rule_id": refused.rule_id,
                    "reason": refused.reason,
                    "next": refused.next,
                },
            )
            self._record_block(state, proposal)
            self._append_block_feedback(state, proposal, refused)
            return None
        verdict = self._evaluate_action(state, proposal)
        if isinstance(verdict, NeedEvidence):
            call = self._evidence_call(verdict)
            state.pending = proposal
            self._trace(
                state,
                "evidence.requested",
                {
                    "rule_id": verdict.rule_id,
                    "call_id": call.call_id,
                    "tool": call.tool,
                    "arguments": call.arguments,
                },
            )
            state.history.append(
                assistant_tool_item(
                    call_id=call.call_id,
                    tool=call.tool,
                    arguments=call.arguments,
                    thought=None,
                )
            )
            self._trace(
                state,
                "action.emitted",
                {
                    "call_id": call.call_id,
                    "tool": call.tool,
                    "arguments": call.arguments,
                    "origin": "guard",
                },
            )
            return CallTool(
                call_id=call.call_id,
                tool=call.tool,
                arguments=call.arguments,
                origin="guard",
                usage=turn.usage,
            )
        if isinstance(verdict, Block):
            self._record_block(state, proposal)
            self._append_block_feedback(state, proposal, verdict)
            return None
        if approved:
            return self._emit_tool_call(
                state,
                turn,
                proposal,
                origin="model",
                approval_id=approval_id,
            )
        return self._approval_flow(state, turn, proposal, [verdict])

    def _evidence_call(self, verdict: NeedEvidence) -> Any:
        if not verdict.calls:
            raise GuardEvaluationError("need_evidence verdict has no calls")
        call = verdict.calls[0]
        spec = self.prompts.tools.get(call.tool)
        if spec is None or spec.kind != ToolKind.READ:
            raise GuardEvaluationError(f"evidence call {call.tool!r} must be a known read tool")
        if not call.call_id:
            call = call.model_copy(update={"call_id": _new_call_id()})
        return call

    def _record_block(self, state: AgentState, proposal: ToolCallProposal) -> None:
        digest = action_hash(state.session_id, proposal.tool, proposal.arguments)
        counts = dict(state.counters.blocks_by_action)
        counts[digest] = counts.get(digest, 0) + 1
        state.counters = state.counters.model_copy(update={"blocks_by_action": counts})

    def _append_block_feedback(
        self, state: AgentState, proposal: ToolCallProposal, verdict: Block
    ) -> None:
        payload = {
            "status": "blocked",
            "rule": verdict.rule_id,
            "reason": verdict.reason,
            "next": verdict.next,
        }
        state.history.append(
            assistant_tool_item(
                call_id=proposal.call_id,
                tool=proposal.tool,
                arguments=proposal.arguments,
                thought=proposal.thought,
            )
        )
        state.history.append(
            ToolResultItem(
                call_id=proposal.call_id,
                tool=proposal.tool,
                content=canonical_json(payload),
                is_error=False,
            )
        )
        state.history.append(
            FeedbackItem(
                text=(
                    f"The call to {proposal.tool!r} was blocked by rule {verdict.rule_id}. "
                    f"{verdict.reason} Next: {verdict.next}"
                )
            )
        )

    # -- approval flow (FR-H1..FR-H12) --------------------------------------

    def _approval_flow(
        self,
        state: AgentState,
        turn: _Turn,
        proposal: ToolCallProposal,
        guard_results: list[Any],
    ) -> StepResult:
        try:
            needed = self.approval_policy.required(proposal, state)
        except Exception as exc:
            raise GuardEvaluationError(f"approval policy raised: {exc}") from exc
        if not needed:
            return self._emit_tool_call(state, turn, proposal, origin="model")
        approval_id = f"apr_{uuid.uuid4().hex}"
        now = self.clock.now()
        expires_at = now + timedelta(seconds=self.approval_timeout_seconds)
        request = ApprovalRequest(
            approval_id=approval_id,
            session_id=state.session_id,
            step=state.step,
            tool=proposal.tool,
            arguments=proposal.arguments,
            action_hash=action_hash(state.session_id, proposal.tool, proposal.arguments),
            guard_results=guard_results,
            thought=proposal.thought,
            last_customer_message=_last_customer_message(state),
            created_at=now,
            expires_at=expires_at,
        )
        describe = getattr(self.approval_policy, "describe", None)
        if callable(describe):
            try:
                info = describe(proposal, state)
            except Exception as exc:
                raise GuardEvaluationError(f"approval policy raised: {exc}") from exc
            if isinstance(info, Mapping):
                amount = info.get("amount_usd")
                risk_reason = info.get("risk_reason")
                facts_used = info.get("facts_used")
                update: dict[str, Any] = {}
                if isinstance(amount, (int, float)) and not isinstance(amount, bool):
                    update["amount_usd"] = float(amount)
                if isinstance(risk_reason, str):
                    update["risk_reason"] = risk_reason
                if isinstance(facts_used, Mapping):
                    update["facts_used"] = dict(facts_used)
                if update:
                    request = request.model_copy(update=update)
        try:
            outcome = self.approvals.request(request)
        except Exception as exc:
            return self._fail(state, "approval_error", str(exc))
        if isinstance(outcome, ApprovalPending):
            state.pending = proposal
            state.pending_approval_id = approval_id
            state.phase = Phase.AWAITING_APPROVAL
            self._persist_state(state)
            self._trace(
                state,
                "approval.requested",
                {
                    "approval_id": approval_id,
                    "tool": proposal.tool,
                    "arguments": proposal.arguments,
                    "action_hash": request.action_hash,
                    "amount_usd": request.amount_usd,
                    "risk_reason": request.risk_reason,
                    "expires_at": expires_at.isoformat(),
                },
            )
            return AwaitApproval(approval_id=approval_id, expires_at=expires_at)
        if isinstance(outcome, ApprovalShadowed):
            self._trace(
                state,
                "approval.shadowed",
                {
                    "approval_id": outcome.approval_id,
                    "tool": proposal.tool,
                    "action_hash": request.action_hash,
                    "would_require": outcome.would_require,
                },
            )
            return self._emit_tool_call(state, turn, proposal, origin="model")
        decision = ApprovalDecision.from_outcome(outcome)
        self._trace(
            state,
            "approval.decided",
            {
                "approval_id": decision.approval_id,
                "status": decision.type,
                "arguments": decision.arguments,
                "reason": decision.reason,
            },
        )
        resolved = self._process_decision(state, turn, proposal, approval_id, decision)
        if resolved is not None:
            return resolved
        return self._run_loop(state, turn)

    def _process_decision(
        self,
        state: AgentState,
        turn: _Turn,
        proposal: ToolCallProposal,
        approval_id: str,
        decision: ApprovalDecision,
    ) -> StepResult | None:
        """Apply a human decision; ``None`` means continue the model loop."""
        if decision.type in ("rejected", "expired"):
            reason = decision.reason or (
                _REJECTED_DEFAULT_REASON if decision.type == "rejected" else _EXPIRED_DEFAULT_REASON
            )
            rejected_hash = action_hash(state.session_id, proposal.tool, proposal.arguments)
            previous = state.facts.facts.get("__rejected_actions__")
            rejected_list = [str(item) for item in previous] if isinstance(previous, list) else []
            if rejected_hash not in rejected_list:
                rejected_list.append(rejected_hash)
            state.facts = state.facts.model_copy(
                update={"facts": {**state.facts.facts, "__rejected_actions__": rejected_list}}
            )
            payload = {
                "status": decision.type,
                "reason": reason,
                "next": (
                    "Do not repeat this exact action. Adjust the plan or tell the "
                    "customer what the reviewer said."
                ),
            }
            state.history.append(
                assistant_tool_item(
                    call_id=proposal.call_id,
                    tool=proposal.tool,
                    arguments=proposal.arguments,
                    thought=proposal.thought,
                )
            )
            state.history.append(
                ToolResultItem(
                    call_id=proposal.call_id,
                    tool=proposal.tool,
                    content=canonical_json(payload),
                    is_error=False,
                )
            )
            state.history.append(
                FeedbackItem(
                    text=(
                        f"The action was not approved ({decision.type}): {reason}. "
                        "Do not repeat it unchanged; explain or change the plan."
                    )
                )
            )
            return None

        final = proposal
        if decision.type == "edited":
            edited = decision.arguments
            if edited is None:
                return self._fail(
                    state, "invalid_edit", "an edited decision must include its arguments"
                )
            if "thought" in edited:
                return self._fail(
                    state, "invalid_edit", "edited arguments must not contain 'thought'"
                )
            schema = self.prompts.plain_schema_for_validation(proposal.tool)
            errors = validate_arguments(schema, edited)
            if proposal.tool == RESPOND_TOOL_NAME:
                message = edited.get("message")
                if isinstance(message, str) and not message.strip():
                    errors.append("message: must not be empty")
            if errors:
                return self._fail(state, "invalid_edit", "; ".join(errors))
            final = proposal.model_copy(update={"arguments": dict(edited)})
        elif decision.arguments is not None:
            return self._fail(state, "invalid_edit", "only an edited decision may carry arguments")

        digest = action_hash(state.session_id, final.tool, final.arguments)
        if final.tool == RESPOND_TOOL_NAME:
            verdict = self._evaluate_output(state, final)
            if isinstance(verdict, Allow):
                try:
                    self.approvals.consume(approval_id, digest)
                except Exception as exc:
                    return self._fail(state, "approval_error", str(exc))
                return self._emit_message(state, turn, final)
            if isinstance(verdict, Block):
                self._append_block_feedback(state, final, verdict)
                return None
            raise GuardEvaluationError("output guard asked for tool evidence")
        verdict = self._evaluate_action(state, final)
        if isinstance(verdict, NeedEvidence):
            statement = self._evidence_call(verdict)
            state.pending = final
            self._trace(
                state,
                "evidence.requested",
                {
                    "rule_id": verdict.rule_id,
                    "call_id": statement.call_id,
                    "tool": statement.tool,
                    "arguments": statement.arguments,
                },
            )
            state.history.append(
                assistant_tool_item(
                    call_id=statement.call_id,
                    tool=statement.tool,
                    arguments=statement.arguments,
                    thought=None,
                )
            )
            self._trace(
                state,
                "action.emitted",
                {
                    "call_id": statement.call_id,
                    "tool": statement.tool,
                    "arguments": statement.arguments,
                    "origin": "guard",
                },
            )
            return CallTool(
                call_id=statement.call_id,
                tool=statement.tool,
                arguments=statement.arguments,
                origin="guard",
                usage=turn.usage,
            )
        if isinstance(verdict, Block):
            self._record_block(state, final)
            self._append_block_feedback(state, final, verdict)
            return None
        return self._emit_tool_call(state, turn, final, origin="model", approval_id=approval_id)

    def _emit_message(self, state: AgentState, turn: _Turn, proposal: ToolCallProposal) -> Respond:
        message = str(proposal.arguments.get("message", ""))
        state.history.append(
            respond_item(call_id=proposal.call_id, message=message, thought=proposal.thought)
        )
        state.history.append(delivered_result(proposal.call_id, RESPOND_TOOL_NAME))
        self._trace(
            state,
            "message.emitted",
            {"call_id": proposal.call_id, "message": message, "end_session": False},
        )
        return Respond(message=message, usage=turn.usage, end_session=False)

    def _emit_tool_call(
        self,
        state: AgentState,
        turn: _Turn,
        proposal: ToolCallProposal,
        *,
        origin: Literal["model", "guard"],
        approval_id: str | None = None,
    ) -> StepResult:
        if approval_id is not None:
            digest = action_hash(state.session_id, proposal.tool, proposal.arguments)
            try:
                self.approvals.consume(approval_id, digest)
            except Exception as exc:
                return self._fail(state, "approval_error", str(exc))
        state.history.append(
            assistant_tool_item(
                call_id=proposal.call_id,
                tool=proposal.tool,
                arguments=proposal.arguments,
                thought=proposal.thought,
            )
        )
        payload: dict[str, Any] = {
            "call_id": proposal.call_id,
            "tool": proposal.tool,
            "arguments": proposal.arguments,
            "origin": origin,
        }
        if approval_id is not None:
            payload["approval_id"] = approval_id
        self._trace(state, "action.emitted", payload)
        spec = self.prompts.tools.get(proposal.tool)
        if spec is not None and spec.kind == ToolKind.TRANSFER:
            state.phase = Phase.TRANSFERRING
        return CallTool(
            call_id=proposal.call_id,
            tool=proposal.tool,
            arguments=proposal.arguments,
            origin=origin,
            usage=turn.usage,
        )

    # -- fallback and forced transfer (FR-R7, FR-R9) -----------------------

    def _fallback(self, state: AgentState, turn: _Turn, exc: _Fallback) -> StepResult:
        if state.counters.fallbacks == 0:
            state.counters = state.counters.model_copy(update={"fallbacks": 1})
            self._trace(
                state,
                "limit.reached",
                {"reason": exc.reason, "detail": exc.detail, "action": "apology"},
            )
            call_id = _new_call_id()
            state.history.append(
                respond_item(call_id=call_id, message=FALLBACK_MESSAGE, thought=None)
            )
            state.history.append(delivered_result(call_id, RESPOND_TOOL_NAME))
            self._trace(
                state,
                "message.emitted",
                {"call_id": call_id, "message": FALLBACK_MESSAGE, "end_session": False},
            )
            return Respond(message=FALLBACK_MESSAGE, usage=turn.usage, end_session=False)
        return self._forced_transfer(state, turn, exc.reason, exc.detail)

    def _forced_transfer(
        self, state: AgentState, turn: _Turn, reason: str, detail: str
    ) -> StepResult:
        self._create_handoff(state, reason)
        self._trace(
            state,
            "limit.reached",
            {"reason": reason, "detail": detail, "action": "transfer"},
        )
        summary = _transfer_summary(state, reason, detail)
        transfer = next(
            (tool for tool in self.prompts.tool_specs if tool.kind == ToolKind.TRANSFER),
            None,
        )
        if transfer is not None:
            call_id = _new_call_id()
            arguments = {"summary": summary}
            state.history.append(
                assistant_tool_item(
                    call_id=call_id, tool=transfer.name, arguments=arguments, thought=None
                )
            )
            state.phase = Phase.TRANSFERRING
            self._trace(
                state,
                "action.emitted",
                {
                    "call_id": call_id,
                    "tool": transfer.name,
                    "arguments": arguments,
                    "origin": "guard",
                },
            )
            return CallTool(
                call_id=call_id,
                tool=transfer.name,
                arguments=arguments,
                origin="guard",
                usage=turn.usage,
            )
        call_id = _new_call_id()
        state.history.append(respond_item(call_id=call_id, message=TRANSFER_MESSAGE, thought=None))
        state.history.append(delivered_result(call_id, RESPOND_TOOL_NAME))
        state.phase = Phase.ENDED
        self._trace(
            state,
            "message.emitted",
            {"call_id": call_id, "message": TRANSFER_MESSAGE, "end_session": True},
        )
        return Respond(message=TRANSFER_MESSAGE, usage=turn.usage, end_session=True)

    # -- misc ----------------------------------------------------------------

    def _persist_state(self, state: AgentState) -> None:
        if self.state_store is None:
            return
        try:
            self.state_store.save_state(state)
        except Exception as exc:
            self._trace(
                state,
                "error.raised",
                {"error_type": "state_store_error", "detail": str(exc)},
            )

    def _create_handoff(self, state: AgentState, reason: str) -> None:
        if self.handoff is None:
            return
        try:
            handoff_id = self.handoff.create(state, reason=reason)
        except Exception as exc:
            self._trace(
                state,
                "error.raised",
                {"error_type": "handoff_error", "detail": str(exc)},
            )
            return
        self._trace(
            state,
            "handoff.created",
            {"handoff_id": handoff_id, "reason": reason, "domain": state.domain},
        )

    def _fail(self, state: AgentState, error_type: str, detail: str) -> Fail:
        self._trace(state, "error.raised", {"error_type": error_type, "detail": detail})
        return Fail(error_type=error_type, detail=detail)

    def _trace(self, state: AgentState, event_type: str, payload: dict[str, Any]) -> None:
        self.trace.emit(TraceEvent(type=event_type, payload=payload, step=state.step))

    def _flag_injection(self, state: AgentState, text: str, *, source: str) -> None:
        phrase = detect_injection(text)
        if phrase is not None:
            self._trace(
                state,
                "guardrail.flagged",
                {"rule_id": "GEN-INJECTION", "detail": phrase, "source": source},
            )

    def _session_limit(self, state: AgentState) -> tuple[str, str] | None:
        """Session limits (FR-G11); the first exceeded limit forces a transfer."""
        facts = state.facts.facts
        if "__started_at__" not in facts:
            facts = {**facts, "__started_at__": self.clock.now().isoformat()}
            state.facts = state.facts.model_copy(update={"facts": facts})
        if state.counters.llm_calls >= self.llm_calls_per_session:
            return (
                "llm_calls_per_session",
                f"session used {state.counters.llm_calls} of {self.llm_calls_per_session} "
                "model calls",
            )
        cost = state.usage.cost_usd
        if cost is not None and cost >= self.usd_per_session:
            return (
                "usd_per_session",
                f"session cost ${cost:.4f} reached the cap of ${self.usd_per_session:.4f}",
            )
        started = facts.get("__started_at__")
        if isinstance(started, str):
            try:
                from datetime import datetime

                elapsed = (self.clock.now() - datetime.fromisoformat(started)).total_seconds()
            except (ValueError, TypeError):
                elapsed = 0.0
            if elapsed >= self.minutes_per_session * 60:
                return (
                    "minutes_per_session",
                    f"session ran {elapsed:.0f}s, at or over the {self.minutes_per_session}-minute "
                    "limit",
                )
        return None


def _open_call(history: list[Any]) -> RawToolCall | None:
    """Return the trailing assistant tool call that still awaits its result."""
    if not history:
        return None
    last = history[-1]
    if isinstance(last, AssistantMessageItem) and last.tool_calls:
        return last.tool_calls[0]
    return None


def _last_customer_message(state: AgentState) -> str | None:
    for item in reversed(state.history):
        if isinstance(item, UserMessageItem):
            return item.text
    return None


def _transfer_summary(state: AgentState, reason: str, detail: str) -> str:
    """Deterministic handoff summary built from state without any model call."""
    last_message = _last_customer_message(state) or "(none)"
    tool_calls = sum(
        1
        for item in state.history
        if isinstance(item, AssistantMessageItem)
        and item.tool_calls
        and item.tool_calls[0].name != RESPOND_TOOL_NAME
    )
    lines = [
        f"Transfer reason: {reason} ({detail}).",
        f"Domain: {state.domain}. Steps: {state.step}. Tool calls: {tool_calls}. "
        f"Environment errors: {state.counters.env_errors}. "
        f"Model calls: {state.counters.llm_calls}.",
        f"Last customer message: {last_message}",
    ]
    summary = "\n".join(lines)
    return summary[:2000]


__all__ = ["FALLBACK_MESSAGE", "ReActMachine", "action_hash", "validate_arguments"]
