"""τ-bench 2.0 run helpers: unique registration, scripted users and offline configs.

Every agent and user registered here gets a per-run unique name so tests and
parallel runs never collide in τ-bench's process-wide registry. Building the
config enforces the invariants of FR-B1: the run executes in-process
(``workers=0``), the communication protocol is validated, and scoring stays
entirely inside τ-bench.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from tau2.data_model.message import UserMessage
from tau2.data_model.simulation import Results, TextRunConfig
from tau2.registry import registry
from tau2.runner.batch import run_domain
from tau2.user.user_simulator import UserState
from tau2.user.user_simulator_base import STOP, HalfDuplexUser

from careagent.adapters.tau2.adapter import CareAgentTau2Agent, make_agent_factory
from careagent.config import DomainConfig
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
from careagent.trace.writer import TraceRecorder


def unique_agent_name(domain: str) -> str:
    """Return a fresh registration name for one agent factory."""
    return f"careagent-{domain}-{uuid.uuid4().hex}"


def unique_user_name() -> str:
    """Return a fresh registration name for one user constructor."""
    return f"careagent-scripted-user-{uuid.uuid4().hex}"


def register_agent(
    domain: str,
    llm: LLMPort,
    *,
    model: str = "fake",
    guard: GuardPort | None = None,
    output_guard: OutputGuardPort | None = None,
    approvals: ApprovalPort | None = None,
    approval_policy: ApprovalPolicyPort | None = None,
    trace: TracePort | TraceRecorder | None = None,
    clock: Clock | None = None,
    domain_config: DomainConfig | None = None,
    react_mode: Literal["single_call", "two_call"] = "single_call",
    tool_choice: str = "required",
    llm_args: Mapping[str, Any] | None = None,
    internal_iterations: int = 6,
    env_errors_before_transfer: int = 8,
    approval_timeout_seconds: int = 900,
    llm_calls_per_session: int = 60,
    minutes_per_session: int = 15,
    usd_per_session: float = 1.0,
    handoff: HandoffPort | None = None,
    state_store: StateStorePort | None = None,
    agent_name: str | None = None,
    created: list[CareAgentTau2Agent] | None = None,
) -> str:
    """Register a CareAgent factory under a unique τ-bench name and return it."""
    name = agent_name or unique_agent_name(domain)
    factory = make_agent_factory(
        domain,
        llm,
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
        llm_calls_per_session=llm_calls_per_session,
        minutes_per_session=minutes_per_session,
        usd_per_session=usd_per_session,
        handoff=handoff,
        state_store=state_store,
        created=created,
    )
    registry.register_agent_factory(factory, name=name)
    return name


def close_agents(agents: Sequence[CareAgentTau2Agent], *, reason: str) -> None:
    """Close every still-open trace session of the agents built for a run."""
    for agent in agents:
        agent.close_open_sessions(reason=reason)


def make_scripted_user(messages: Sequence[str]) -> type[HalfDuplexUser[Any]]:
    """Build a half-duplex user that plays ``messages`` in order, then stops."""
    script = tuple(messages)
    if not script:
        raise ValueError("a scripted user needs at least one message")

    class ScriptedUser(HalfDuplexUser[Any]):
        """Deterministic offline customer for τ-bench runs (FR-B1)."""

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(
                instructions=kwargs.get("instructions"),
                tools=kwargs.get("tools"),
            )

        def set_seed(self, seed: int) -> None:
            return None

        def get_init_state(self, message_history: list[Any] | None = None) -> UserState:
            return UserState(system_messages=[], messages=list(message_history or []))

        def generate_next_message(
            self, message: Any, state: UserState
        ) -> tuple[UserMessage, UserState]:
            sent = sum(
                1
                for item in state.messages
                if isinstance(item, UserMessage) and not item.is_tool_call()
            )
            text = script[sent] if sent < len(script) else STOP
            reply = UserMessage.text(text)
            state.messages.append(reply)
            return reply, state

    ScriptedUser.__name__ = "ScriptedCareAgentUser"
    ScriptedUser.__qualname__ = "ScriptedCareAgentUser"
    return ScriptedUser


def register_scripted_user(
    messages: Sequence[str],
    *,
    name: str | None = None,
) -> str:
    """Register a scripted customer under a unique name and return the name."""
    registered = name or unique_user_name()
    registry.register_user(make_scripted_user(messages), name=registered)
    return registered


def text_run_config(**overrides: Any) -> TextRunConfig:
    """Build a TextRunConfig pinned to in-process execution and strict protocol.

    Raises:
        ValueError: if the caller asks for worker processes or relaxes the
            communication protocol, both of which FR-B1 forbids.
    """
    workers = overrides.setdefault("workers", 0)
    if workers != 0:
        raise ValueError("FR-B1 requires an in-process run: workers must be 0")
    enforce = overrides.setdefault("enforce_communication_protocol", True)
    if enforce is not True:
        raise ValueError("FR-B1 requires enforce_communication_protocol=True")
    return TextRunConfig(**overrides)


def run_text(config: TextRunConfig) -> Results:
    """Run one text configuration in-process through τ-bench and return results."""
    if config.workers != 0:
        raise ValueError("FR-B1 requires an in-process run: workers must be 0")
    if not config.enforce_communication_protocol:
        raise ValueError("FR-B1 requires enforce_communication_protocol=True")
    return cast(Results, run_domain(config))


def tau2_default_models() -> dict[str, str]:
    """Default agent, user simulator and judge models from tau-bench (FR-B9)."""
    from tau2 import config as tau2_config

    return {
        "agent": str(tau2_config.DEFAULT_LLM_AGENT),
        "user": str(tau2_config.DEFAULT_LLM_USER),
        "nl_assertions": str(tau2_config.DEFAULT_LLM_NL_ASSERTIONS),
        "communicate": str(tau2_config.DEFAULT_SEMANTIC_COMMUNICATE_MODEL),
    }


def apply_nl_assertion_override(model: str) -> None:
    """Patch tau-bench's NL-assertion judge constant for the dev profile (fact 9)."""
    from tau2.evaluator import evaluator_nl_assertions

    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = model


def count_tasks(domain: str, split: str) -> int:
    """Number of tasks in one domain split (FR-B3)."""
    from tau2.runner.helpers import get_tasks

    return len(get_tasks(domain, split))


def load_results(path: str | Path) -> Results:
    """Load τ-bench results from a results file or its parent directory."""
    target = Path(path)
    if target.is_dir():
        target = target / "results.json"
    if not target.is_file():
        raise FileNotFoundError(f"results file not found: {target}")
    return cast(Results, Results.load(target))
