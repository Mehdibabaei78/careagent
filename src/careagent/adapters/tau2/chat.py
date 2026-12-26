"""Customer-side chat session backed by a real τ-bench environment (FR-I2).

A person types messages and plays the customer; the CareAgent adapter answers
with assistant messages and tool calls. While the agent is calling tools, the
session executes them against the environment until the agent replies in text.
In domains with customer device tools (telecom, mock), ``/tools`` lists them
and ``/do`` runs one directly against the environment.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from tau2.agent.base_agent import AgentError
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    UserMessage,
)
from tau2.registry import registry
from tau2.runner.helpers import get_tasks

from careagent.adapters.tau2.adapter import CareAgentTau2Agent, tool_spec_from_tau2
from careagent.chat import ChatError
from careagent.config import DOMAINS_DIR, AppConfig, DomainConfig, load_domain_config
from careagent.core.errors import CareAgentError
from careagent.core.ports import Clock, LLMPort, SystemClock, TracePort
from careagent.hitl.gateway import ApprovalGateway, EditRefused, Prompter, RefusalHandler
from careagent.hitl.handoff import FileHandoffStore
from careagent.hitl.store import ApprovalStore
from careagent.trace.writer import TraceRecorder, safe_session_filename
from careagent.wiring import build_guard, build_output_guard, build_risk_policy, tool_kinds

DEFAULT_GREETING = "Hi! How can I help you today?"
MAX_TOOL_ROUNDS = 20
NO_USER_TOOLS = "This domain has no customer tools."
COMMANDS_HELP = "Commands: /tools  /do NAME key=value  /help  /quit"


def get_task(domain: str, task_id: str) -> Any:
    """Load one task by id, raising ``ChatError`` when it does not exist."""
    try:
        tasks = get_tasks(domain, task_ids=[task_id])
    except ValueError as exc:
        raise ChatError(f"task {task_id!r} was not found in domain {domain!r}") from exc
    if not tasks:
        raise ChatError(f"task {task_id!r} was not found in domain {domain!r}")
    return tasks[0]


def build_environment(domain: str, task: Any = None) -> Any:
    """Create the domain environment and apply the task's initial state."""
    env = registry.get_env_constructor(domain)()
    if task is not None:
        state = task.initial_state
        if state is not None:
            env.set_state(
                state.initialization_data,
                state.initialization_actions,
                list(state.message_history or []),
            )
    return env


def _greeting_for(task: Any) -> str:
    if task is None:
        return DEFAULT_GREETING
    opener = getattr(task, "agent_opener", None)
    if isinstance(opener, str) and opener.strip():
        return opener.strip()
    return DEFAULT_GREETING


def _tool_parameters(tool: Any) -> tuple[dict[str, Any], list[str]]:
    schema = getattr(tool, "openai_schema", None)
    function = schema.get("function") if isinstance(schema, Mapping) else None
    parameters = function.get("parameters") if isinstance(function, Mapping) else None
    if not isinstance(parameters, Mapping):
        return {}, []
    properties = parameters.get("properties")
    required = parameters.get("required")
    props = dict(properties) if isinstance(properties, Mapping) else {}
    req = [str(name) for name in required] if isinstance(required, list) else []
    return props, req


def _tool_signature(tool: Any) -> str:
    props, required = _tool_parameters(tool)
    params = [str(name) if name in required else f"[{name}]" for name in props]
    signature = f"{tool.name}({', '.join(params)})"
    description = getattr(tool, "short_desc", None)
    if isinstance(description, str) and description.strip():
        signature = f"{signature}: {description}"
    return signature


def _type_of(spec: Any) -> str:
    if isinstance(spec, Mapping):
        kind = spec.get("type")
        if isinstance(kind, str):
            return kind
        alternatives = spec.get("anyOf")
        if isinstance(alternatives, list):
            for alt in alternatives:
                if isinstance(alt, Mapping) and isinstance(alt.get("type"), str):
                    return str(alt["type"])
    return "string"


def _convert_value(tool_name: str, arg_name: str, kind: str, raw: str) -> Any:
    if kind == "integer":
        try:
            return int(raw)
        except ValueError as exc:
            raise ChatError(
                f"argument {arg_name!r} of {tool_name!r} must be an integer, got {raw!r}"
            ) from exc
    if kind == "number":
        try:
            return float(raw)
        except ValueError as exc:
            raise ChatError(
                f"argument {arg_name!r} of {tool_name!r} must be a number, got {raw!r}"
            ) from exc
    if kind == "boolean":
        lowered = raw.strip().lower()
        if lowered in ("true", "yes", "1"):
            return True
        if lowered in ("false", "no", "0"):
            return False
        raise ChatError(
            f"argument {arg_name!r} of {tool_name!r} must be true or false, got {raw!r}"
        )
    return raw


def _convert_arguments(tool: Any, tool_name: str, arguments: Mapping[str, str]) -> dict[str, Any]:
    props, required = _tool_parameters(tool)
    valid = [str(name) for name in props]
    for arg_name in arguments:
        if arg_name not in valid:
            valid_list = ", ".join(valid) if valid else "none"
            raise ChatError(
                f"unknown argument {arg_name!r} for {tool_name!r} (valid arguments: {valid_list})"
            )
    missing = [name for name in required if name not in arguments]
    if missing:
        raise ChatError(f"missing required argument(s) for {tool_name!r}: {', '.join(missing)}")
    return {
        arg_name: _convert_value(tool_name, arg_name, _type_of(props.get(arg_name)), raw)
        for arg_name, raw in arguments.items()
    }


class Tau2ChatSession:
    """A ``ChatSession`` that runs the CareAgent adapter on a τ-bench env."""

    def __init__(
        self,
        domain: str,
        env: Any,
        agent: CareAgentTau2Agent,
        greeting: str,
        task: Any = None,
    ) -> None:
        self._domain = domain
        self._env = env
        self._agent = agent
        self._greeting = greeting
        self._task = task
        self._state = agent.get_init_state(message_history=[AssistantMessage.text(greeting)])

    def intro(self) -> str:
        lines = [f"CareAgent chat (domain: {self._domain})"]
        if self._task is not None:
            lines.append(f"Task: {self._task.id}")
            lines.append("Cue card (you play the customer):")
            lines.append(str(self._task.user_scenario))
        lines.append(COMMANDS_HELP)
        lines.append("")
        lines.append(f"Agent: {self._greeting}")
        return "\n".join(lines)

    def _user_tools(self) -> list[Any]:
        try:
            return list(self._env.get_user_tools())
        except ValueError:
            return []

    def list_tools(self) -> str:
        tools = self._user_tools()
        if not tools:
            return NO_USER_TOOLS
        lines = ["Customer tools:"]
        lines.extend(f"  {_tool_signature(tool)}" for tool in tools)
        return "\n".join(lines)

    def run_tool(self, name: str, arguments: dict[str, str]) -> str:
        tools = self._user_tools()
        if not tools:
            raise ChatError(NO_USER_TOOLS)
        tool = next((candidate for candidate in tools if candidate.name == name), None)
        if tool is None:
            raise ChatError(f"unknown customer tool {name!r}; use /tools to list them")
        converted = _convert_arguments(tool, name, arguments)
        try:
            result = self._env.use_user_tool(name, **converted)
            self._env.sync_tools()
        except Exception as exc:
            raise ChatError(f"{name} failed: {exc}") from exc
        rendered = str(self._env.to_json_str(result))
        return rendered or "(no output)"

    def send(self, text: str) -> str:
        message: Any = UserMessage.text(text)
        try:
            reply, self._state = self._agent.generate_next_message(message, self._state)
            rounds = 0
            while reply.is_tool_call():
                rounds += 1
                if rounds > MAX_TOOL_ROUNDS:
                    raise ChatError(f"agent exceeded {MAX_TOOL_ROUNDS} tool rounds in one turn")
                responses = [self._env.get_response(call) for call in (reply.tool_calls or [])]
                tool_message: Any
                if len(responses) == 1:
                    tool_message = responses[0]
                else:
                    tool_message = MultiToolMessage(tool_messages=responses)
                reply, self._state = self._agent.generate_next_message(tool_message, self._state)
        except (AgentError, CareAgentError) as exc:
            return f"Agent error: {exc}"
        content = reply.content
        return content if isinstance(content, str) else ""

    def close(self) -> None:
        """Close the agent's trace session, if one is open (idempotent)."""
        self._agent.end_session(self._state, reason="closed")


def _resolve_domain_config(domain: str, domain_config: DomainConfig | None) -> DomainConfig:
    if domain_config is not None:
        return domain_config
    candidate = DOMAINS_DIR / f"{domain}.yaml"
    if candidate.is_file():
        return load_domain_config(domain, candidate)
    return DomainConfig(domain=domain)


def build_chat_session(
    domain: str,
    llm: LLMPort,
    *,
    task_id: str | None = None,
    model: str = "fake",
    tool_choice: str = "required",
    llm_args: Mapping[str, Any] | None = None,
    domain_config: DomainConfig | None = None,
    trace: TracePort | TraceRecorder | None = None,
    clock: Clock | None = None,
    app_config: AppConfig | None = None,
    prompter: Prompter | None = None,
    refusal_handler: Callable[[EditRefused], None] | RefusalHandler | None = None,
) -> Tau2ChatSession:
    """Build a chat session for one domain, optionally seeded with a task."""
    task = get_task(domain, task_id) if task_id is not None else None
    env = build_environment(domain, task)
    resolved_clock: Clock = clock if clock is not None else SystemClock()
    guard: Any = None
    output_guard: Any = None
    approval_policy: Any = None
    approvals: Any = None
    handoff: Any = None
    state_store: Any = None
    limits: dict[str, Any] = {}
    if app_config is not None:
        config = _resolve_domain_config(domain, domain_config)
        specs = [tool_spec_from_tau2(tool, config) for tool in env.get_tools()]
        guard = build_guard(
            domain=domain,
            domain_config=config,
            tool_specs=specs,
            app_config=app_config,
            complete=llm.complete,
            model=model,
            policy=env.get_policy(),
            clock=resolved_clock,
        )
        output_guard = build_output_guard(specs)
        approval_policy = build_risk_policy(config, app_config)
        store = ApprovalStore(Path(app_config.trace.dir) / "approvals.sqlite3")
        mode = app_config.hitl.mode or "prompt"
        approvals = ApprovalGateway(
            store=store,
            mode=mode,
            clock=resolved_clock,
            timeout_seconds=app_config.hitl.timeout_seconds,
            guard=guard,
            prompter=prompter,
            refusal_handler=refusal_handler,
        )

        def _trace_link(state: Any) -> str | None:
            if isinstance(trace, TraceRecorder):
                name = safe_session_filename(str(state.session_id))
                return str(trace.traces_dir / f"{name}.jsonl")
            return None

        handoff = FileHandoffStore(
            Path(app_config.trace.dir) / "handoffs",
            tool_kinds=tool_kinds(specs),
            clock=resolved_clock,
            trace_link=_trace_link,
        )
        state_store = store
        limits = {
            "internal_iterations": app_config.limits.internal_iterations,
            "env_errors_before_transfer": app_config.limits.env_errors_before_transfer,
            "llm_calls_per_session": app_config.limits.llm_calls_per_session,
            "minutes_per_session": app_config.limits.minutes_per_session,
            "usd_per_session": app_config.limits.usd_per_session,
        }
    agent = CareAgentTau2Agent(
        tools=list(env.get_tools()),
        domain_policy=env.get_policy(),
        domain=domain,
        llm=llm,
        model=model,
        tool_choice=tool_choice,
        llm_args=llm_args,
        domain_config=domain_config,
        trace=trace,
        clock=resolved_clock,
        guard=guard,
        output_guard=output_guard,
        approvals=approvals,
        approval_policy=approval_policy,
        handoff=handoff,
        state_store=state_store,
        approval_timeout_seconds=(
            app_config.hitl.timeout_seconds if app_config is not None else 900
        ),
        **limits,
    )
    greeting = _greeting_for(task)
    return Tau2ChatSession(domain, env, agent, greeting, task)
