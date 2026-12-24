"""τ-bench 2.0 agent adapter (FR-R12, FR-R1, FR-R2..R10).

Binds the framework-free ReAct machine to the τ-bench half-duplex agent
protocol. The factory ignores every τ-bench argument except the tools and the
domain policy: in particular it never reads ``task`` (FR-R12), so the agent can
never learn the simulated customer's goals or the evaluator's expectations.
Tool execution and scoring stay entirely inside τ-bench; the agent only turns
one incoming τ-bench message into one outgoing ``AssistantMessage``.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from tau2.agent.base_agent import AgentError, HalfDuplexAgent, is_valid_agent_history_message
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from careagent.config import DOMAINS_DIR, DomainConfig, load_domain_config
from careagent.core.errors import SchemaValidationError
from careagent.core.history import assistant_tool_item
from careagent.core.machine import ReActMachine
from careagent.core.models import (
    AgentState,
    ApprovalOutcome,
    ApprovalRequest,
    AssistantMessageItem,
    AwaitApproval,
    CallTool,
    ConfirmationState,
    Counters,
    CustomerSaid,
    FactStoreData,
    Fail,
    HistoryItem,
    Observation,
    Phase,
    Respond,
    StepResult,
    ToolResultItem,
    ToolReturned,
    ToolSpec,
    Usage,
    UserMessageItem,
)
from careagent.core.ports import (
    AllowAllGuard,
    AllowAllOutputGuard,
    ApprovalPolicyPort,
    ApprovalPort,
    Clock,
    GuardPort,
    LLMPort,
    NoApprovalPolicy,
    NullTrace,
    OutputGuardPort,
    SystemClock,
    TracePort,
)
from careagent.core.prompts import THOUGHT_PARAM, PromptSet


class Tau2AgentState(BaseModel):
    """The τ-bench agent state handed between orchestrator turns."""

    model_config = ConfigDict(extra="forbid")

    agent_state: AgentState


class _NoApprovals:
    """Placeholder approval transport for drivers without a human channel."""

    def request(self, req: ApprovalRequest) -> ApprovalOutcome:
        raise RuntimeError("approval transport is not configured")

    def consume(self, approval_id: str, action_hash: str) -> None:
        raise RuntimeError("approval transport is not configured")


def _resolve_domain_config(domain: str, domain_config: DomainConfig | None) -> DomainConfig:
    """Use the explicit domain config, else the YAML file when one exists."""
    if domain_config is not None:
        return domain_config
    candidate = DOMAINS_DIR / f"{domain}.yaml"
    if candidate.is_file():
        return load_domain_config(domain, candidate)
    return DomainConfig(domain=domain)


def tool_spec_from_tau2(tool: Any, domain_config: DomainConfig) -> ToolSpec:
    """Convert one τ-bench environment tool into a core ``ToolSpec``."""
    name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name:
        raise SchemaValidationError("tau2 tool has no name")
    schema = getattr(tool, "openai_schema", None)
    function = schema.get("function") if isinstance(schema, Mapping) else None
    if not isinstance(function, Mapping):
        raise SchemaValidationError(f"tool {name!r}: openai_schema has no 'function' object")
    schema_name = function.get("name")
    if schema_name != name:
        raise SchemaValidationError(f"tool {name!r}: openai_schema names the tool {schema_name!r}")
    description = function.get("description", "")
    if not isinstance(description, str):
        raise SchemaValidationError(f"tool {name!r}: description must be a string")
    parameters = function.get("parameters")
    if not isinstance(parameters, Mapping):
        raise SchemaValidationError(f"tool {name!r}: parameters must be a JSON schema object")
    return ToolSpec(
        name=name,
        description=description,
        parameters=copy.deepcopy(dict(parameters)),
        kind=domain_config.tool_kind(name),
    )


def _pop_thought(arguments: dict[str, Any]) -> str | None:
    """Remove ``thought`` from tool arguments; reject non-string values."""
    if THOUGHT_PARAM not in arguments:
        return None
    raw = arguments.pop(THOUGHT_PARAM)
    if not isinstance(raw, str):
        raise AgentError("tool call argument 'thought' must be a string")
    text = raw.strip()
    return text or None


def _history_from_tau2(history: list[Any]) -> list[HistoryItem]:
    """Rebuild the private history from a valid τ-bench agent history.

    A trailing assistant tool call without its result is allowed: that is the
    boundary where the orchestrator executes the call and later hands us the
    ``ToolMessage``. Every completed call/result pair still has to be valid.
    """
    items: list[HistoryItem] = []
    open_calls: dict[str, str] = {}
    pending_id: str | None = None
    for index, message in enumerate(history):
        if not is_valid_agent_history_message(message):
            kind = type(message).__name__
            raise AgentError(f"history message {index} of type {kind!r} cannot be replayed")
        if isinstance(message, AssistantMessage):
            if pending_id is not None:
                raise AgentError(
                    f"history message {index}: assistant message starts before the "
                    f"tool result for {pending_id!r}"
                )
            if message.is_tool_call():
                calls = message.tool_calls or []
                if len(calls) != 1:
                    raise AgentError(
                        f"history message {index}: assistant message has {len(calls)} "
                        "tool calls; one is allowed"
                    )
                if message.has_text_content():
                    raise AgentError(
                        f"history message {index}: assistant message mixes text and a tool call"
                    )
                call = calls[0]
                if not isinstance(call.arguments, Mapping):
                    raise AgentError(
                        f"history message {index}: tool call {call.name!r} "
                        "arguments are not an object"
                    )
                arguments = copy.deepcopy(dict(call.arguments))
                try:
                    thought = _pop_thought(arguments)
                except AgentError as exc:
                    raise AgentError(f"history message {index}: {exc}") from exc
                items.append(
                    assistant_tool_item(
                        call_id=call.id, tool=call.name, arguments=arguments, thought=thought
                    )
                )
                open_calls[call.id] = call.name
                pending_id = call.id
            else:
                text = message.content
                if not isinstance(text, str) or not text.strip():
                    raise AgentError(f"history message {index}: assistant text message is empty")
                items.append(AssistantMessageItem(content=text))
        elif isinstance(message, UserMessage):
            items.append(UserMessageItem(text=message.content or ""))
        else:
            result = message
            if not isinstance(result, ToolMessage):
                kind = type(result).__name__
                raise AgentError(f"history message {index} of type {kind!r} cannot be replayed")
            call_id = result.id
            tool = open_calls.pop(call_id, None)
            if tool is None:
                raise AgentError(f"tool result {call_id!r} has no matching assistant tool call")
            if pending_id != call_id:
                raise AgentError(
                    f"history message {index}: tool result {call_id!r} does not follow "
                    f"its tool call {pending_id!r}"
                )
            pending_id = None
            items.append(
                ToolResultItem(
                    call_id=call_id,
                    tool=tool,
                    content=result.content or "",
                    is_error=bool(result.error),
                )
            )
    return items


def _tool_observation(message: Any) -> Observation:
    """Map one τ-bench tool result message to ``ToolReturned``."""
    if message.requestor != "assistant":
        raise AgentError(
            f"tool result {message.id!r} was requested by {message.requestor!r}, not 'assistant'"
        )
    return ToolReturned(
        call_id=message.id,
        content=message.content or "",
        is_error=bool(message.error),
    )


def _observation_from_tau2(message: Any) -> Observation:
    """Map the incoming τ-bench message to a core observation."""
    if message is None:
        raise AgentError("agent received no message")
    if isinstance(message, UserMessage):
        if message.is_tool_call():
            raise AgentError("customer message must not contain tool calls")
        text = message.content
        if not isinstance(text, str) or not text.strip():
            raise AgentError("customer message is empty")
        return CustomerSaid(text=text)
    if isinstance(message, MultiToolMessage):
        tool_messages = message.tool_messages or []
        if len(tool_messages) != 1:
            raise AgentError(f"expected exactly one tool result, got {len(tool_messages)}")
        return _tool_observation(tool_messages[0])
    if isinstance(message, ToolMessage):
        return _tool_observation(message)
    raise AgentError(f"unsupported message type {type(message).__name__!r}")


def _usage_fields(usage: Usage) -> tuple[float | None, dict[str, int]]:
    """Provider usage dict and cost for one emitted assistant message."""
    return (
        usage.cost_usd,
        {
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
            "total_tokens": usage.input_tokens + usage.output_tokens,
        },
    )


def _to_tau2_message(result: StepResult, agent_state: AgentState) -> AssistantMessage:
    """Map one core ``StepResult`` to the outgoing τ-bench message."""
    raw_data: dict[str, Any] = {
        "careagent": {"session_id": agent_state.session_id, "step": agent_state.step}
    }
    if isinstance(result, Respond):
        if not result.message.strip():
            raise AgentError("respond message is empty")
        cost, usage = _usage_fields(result.usage)
        return AssistantMessage.text(
            result.message,
            tool_calls=None,
            cost=cost,
            usage=usage,
            raw_data=raw_data,
        )
    if isinstance(result, CallTool):
        cost, usage = _usage_fields(result.usage)
        return AssistantMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCall(
                    id=result.call_id,
                    name=result.tool,
                    arguments=copy.deepcopy(result.arguments),
                )
            ],
            cost=cost,
            usage=usage,
            raw_data=raw_data,
        )
    if isinstance(result, AwaitApproval):
        raise AgentError(
            f"human approval is required (approval {result.approval_id!r}) "
            "and this driver has no approval channel"
        )
    if isinstance(result, Fail):
        raise AgentError(f"{result.error_type}: {result.detail}")
    raise AgentError(f"unsupported step result {type(result).__name__!r}")


class CareAgentTau2Agent(HalfDuplexAgent):
    """A τ-bench half-duplex agent backed by ``ReActMachine``."""

    def __init__(
        self,
        tools: list[Any],
        domain_policy: str,
        *,
        domain: str,
        llm: LLMPort,
        model: str = "fake",
        guard: GuardPort | None = None,
        output_guard: OutputGuardPort | None = None,
        approvals: ApprovalPort | None = None,
        approval_policy: ApprovalPolicyPort | None = None,
        trace: TracePort | None = None,
        clock: Clock | None = None,
        domain_config: DomainConfig | None = None,
        react_mode: Literal["single_call", "two_call"] = "single_call",
        tool_choice: str = "required",
        llm_args: Mapping[str, Any] | None = None,
        internal_iterations: int = 6,
        env_errors_before_transfer: int = 8,
        approval_timeout_seconds: int = 900,
    ) -> None:
        super().__init__(tools, domain_policy)
        self.domain = domain
        self.seed: int | None = None
        config = _resolve_domain_config(domain, domain_config)
        specs = [tool_spec_from_tau2(tool, config) for tool in tools]
        prompts = PromptSet(policy=domain_policy, tools=specs)
        self._machine = ReActMachine(
            prompts=prompts,
            llm=llm,
            guard=guard if guard is not None else AllowAllGuard(),
            output_guard=output_guard if output_guard is not None else AllowAllOutputGuard(),
            approvals=approvals if approvals is not None else _NoApprovals(),
            approval_policy=(
                approval_policy if approval_policy is not None else NoApprovalPolicy()
            ),
            trace=trace if trace is not None else NullTrace(),
            clock=clock if clock is not None else SystemClock(),
            model=model,
            react_mode=react_mode,
            llm_args=dict(llm_args) if llm_args is not None else None,
            tool_choice=tool_choice,
            internal_iterations=internal_iterations,
            env_errors_before_transfer=env_errors_before_transfer,
            approval_timeout_seconds=approval_timeout_seconds,
        )

    def set_seed(self, seed: int) -> None:
        """Store the seed; the machine itself is deterministic."""
        self.seed = seed

    def get_init_state(self, message_history: list[Any] | None = None) -> Tau2AgentState:
        """Build the initial state, optionally replaying an existing history."""
        history: list[HistoryItem] = []
        if message_history is not None:
            history = _history_from_tau2(list(message_history))
        agent_state = AgentState(
            session_id=uuid.uuid4().hex,
            domain=self.domain,
            phase=Phase.RUNNING,
            step=0,
            history=history,
            facts=FactStoreData(),
            pending=None,
            pending_approval_id=None,
            confirmation=ConfirmationState(),
            counters=Counters(),
            usage=Usage(),
        )
        return Tau2AgentState(agent_state=agent_state)

    def generate_next_message(
        self, message: Any, state: Tau2AgentState
    ) -> tuple[AssistantMessage, Tau2AgentState]:
        """Turn one customer or tool message into the next assistant message."""
        if not isinstance(state, Tau2AgentState):
            raise AgentError(f"expected Tau2AgentState, got {type(state).__name__!r}")
        observation = _observation_from_tau2(message)
        result = self._machine.step(state.agent_state, observation)
        return _to_tau2_message(result, state.agent_state), state


def make_agent_factory(
    domain: str,
    llm: LLMPort,
    *,
    model: str = "fake",
    guard: GuardPort | None = None,
    output_guard: OutputGuardPort | None = None,
    approvals: ApprovalPort | None = None,
    approval_policy: ApprovalPolicyPort | None = None,
    trace: TracePort | None = None,
    clock: Clock | None = None,
    domain_config: DomainConfig | None = None,
    react_mode: Literal["single_call", "two_call"] = "single_call",
    tool_choice: str = "required",
    llm_args: Mapping[str, Any] | None = None,
    internal_iterations: int = 6,
    env_errors_before_transfer: int = 8,
    approval_timeout_seconds: int = 900,
) -> Callable[..., CareAgentTau2Agent]:
    """Build a τ-bench agent factory bound to one domain and one LLM.

    The returned callable accepts the arguments τ-bench passes to agent
    factories and deliberately ignores all of them except ``tools`` and
    ``domain_policy``. ``task`` is never read (FR-R12).
    """

    def factory(tools: Any, domain_policy: str, **kwargs: Any) -> CareAgentTau2Agent:
        del kwargs
        return CareAgentTau2Agent(
            tools=list(tools),
            domain_policy=domain_policy,
            domain=domain,
            llm=llm,
            model=model,
            guard=guard,
            output_guard=output_guard,
            approvals=approvals,
            approval_policy=approval_policy,
            trace=trace,
            clock=clock,
            domain_config=domain_config,
            react_mode=react_mode,
            tool_choice=tool_choice,
            llm_args=llm_args,
            internal_iterations=internal_iterations,
            env_errors_before_transfer=env_errors_before_transfer,
            approval_timeout_seconds=approval_timeout_seconds,
        )

    return factory
