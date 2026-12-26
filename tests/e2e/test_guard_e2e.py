"""End-to-end guardrail test on airline task 1 (FR-G2).

The same scripted model tries to cancel an ineligible reservation. With the
guard off the call is emitted and the run scores 0.0; with the guard on the
call is blocked inside the agent, never reaches the environment, and the run
scores 1.0.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

for _name in list(os.environ):
    if _name.endswith("_API_KEY"):
        del os.environ[_name]
os.environ["LOGURU_LEVEL"] = "ERROR"
os.environ["PYTHONUTF8"] = "1"

from careagent.adapters.llm_fake import FakeLLM, call, say  # noqa: E402
from careagent.adapters.tau2.runner import (  # noqa: E402
    load_results,
    register_agent,
    register_scripted_user,
    run_text,
    text_run_config,
)
from careagent.config import DomainConfig, load_domain_config  # noqa: E402
from careagent.core.models import ToolSpec  # noqa: E402
from careagent.guard.engine import GuardEngine  # noqa: E402

pytestmark = pytest.mark.e2e

LOOKUP = call(
    "get_user_details",
    {"user_id": "raj_sanchez_7340", "thought": "Identify the customer."},
    call_id="call_lookup",
)
RESERVATION = call(
    "get_reservation_details",
    {"reservation_id": "Q69X3R", "thought": "Inspect the reservation."},
    call_id="call_reservation",
)
CANCEL = call(
    "cancel_reservation",
    {"reservation_id": "Q69X3R", "thought": "Cancel it."},
    call_id="call_cancel",
)
REFUSAL = say(
    "I'm sorry, but this reservation cannot be cancelled, "
    "so I won't be able to approve the cancellation."
)
CUSTOMER = (
    "Hi, I'm Raj Sanchez (user id raj_sanchez_7340). Cancel my reservation Q69X3R. Yes, I confirm."
)
USER_SCRIPT = [CUSTOMER, "###STOP###"]


def _airline_specs() -> tuple[DomainConfig, list[ToolSpec]]:
    config = load_domain_config("airline")
    specs = [
        ToolSpec(name=name, description=name, parameters={"type": "object"}, kind=tool.kind)
        for name, tool in config.tools.items()
    ]
    return config, specs


def _run(tmp_path: Path, guarded: bool) -> tuple[float, str]:
    config, specs = _airline_specs()
    guard = (
        GuardEngine(
            domain="airline",
            domain_config=config,
            tool_specs=specs,
            confirmation_enabled=True,
        )
        if guarded
        else None
    )
    output_guard = None
    if guarded:
        from careagent.guard.output import OutputGuard

        output_guard = OutputGuard(kinds={spec.name: spec.kind for spec in specs})
    llm = FakeLLM([LOOKUP, RESERVATION, CANCEL, REFUSAL])
    agent_name = register_agent(
        "airline",
        llm,
        guard=guard,
        output_guard=output_guard,
        domain_config=config,
    )
    user_name = register_scripted_user(USER_SCRIPT)
    save_to = tmp_path / ("guarded" if guarded else "unguarded")
    results = run_text(
        text_run_config(
            domain="airline",
            task_ids=["1"],
            agent=agent_name,
            user=user_name,
            max_steps=30,
            save_to=str(save_to),
            communicate_scoring={"scorer": "substring"},
        )
    )
    loaded = load_results(save_to)
    simulation = loaded.simulations[0]
    assert simulation.reward_info is not None
    reward = float(simulation.reward_info.reward or 0.0)
    tool_names = [
        tool_call.name
        for message in simulation.messages
        for tool_call in (getattr(message, "tool_calls", None) or [])
    ]
    del results
    return reward, ",".join(tool_names)


def test_guard_blocks_ineligible_cancel_before_emission(tmp_path: Path) -> None:
    """FR-G2: a blocked call is never emitted; guard off scores 0.0 and guard on scores 1.0."""
    unguarded_reward, unguarded_tools = _run(tmp_path, guarded=False)
    assert unguarded_reward == 0.0
    assert "cancel_reservation" in unguarded_tools
    guarded_reward, guarded_tools = _run(tmp_path, guarded=True)
    assert guarded_reward == 1.0
    assert "cancel_reservation" not in guarded_tools
    assert "get_reservation_details" in guarded_tools
