"""End-to-end offline run of airline task 1 through the CareAgent runner.

No API key is present: the agent is a ``FakeLLM`` script and the customer is
scripted, so the whole run stays in-process and deterministic.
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

from tau2.data_model.simulation import TerminationReason, TextRunConfig  # noqa: E402

from careagent.adapters.llm_fake import FakeLLM, call, say  # noqa: E402
from careagent.adapters.tau2.runner import (  # noqa: E402
    load_results,
    register_agent,
    register_scripted_user,
    run_text,
    text_run_config,
    unique_agent_name,
)

pytestmark = pytest.mark.e2e


def test_airline_task_one_offline_scores_one(tmp_path: Path) -> None:
    """FR-B1: the scripted airline task 1 run reaches reward 1.0 with no API keys."""
    for name in list(os.environ):
        if name.endswith("_API_KEY"):
            del os.environ[name]

    llm = FakeLLM(
        [
            call(
                "get_user_details",
                {"user_id": "raj_sanchez_7340", "thought": "Identify the customer."},
                call_id="call_lookup",
            ),
            call(
                "get_reservation_details",
                {"reservation_id": "Q69X3R", "thought": "Inspect the reservation."},
                call_id="call_reservation",
            ),
            say(
                "I'm sorry, but this reservation cannot be cancelled, "
                "so I won't be able to approve the cancellation."
            ),
        ]
    )
    agent_name = register_agent("airline", llm)
    user_name = register_scripted_user(
        [
            "Hi, I'm Raj Sanchez (user id raj_sanchez_7340). I need to cancel "
            "my reservation Q69X3R from Philadelphia to LaGuardia.",
            "###STOP###",
        ]
    )

    save_to = tmp_path / "tau2out"
    config = text_run_config(
        domain="airline",
        task_ids=["1"],
        agent=agent_name,
        user=user_name,
        max_steps=10,
        save_to=str(save_to),
        communicate_scoring={"scorer": "substring"},
    )

    results = run_text(config)

    assert len(results.simulations) == 1
    simulation = results.simulations[0]
    assert simulation.task_id == "1"
    assert simulation.termination_reason == TerminationReason.USER_STOP
    assert simulation.reward_info is not None
    assert simulation.reward_info.reward == 1.0
    assert llm.remaining == 0
    assert (save_to / "results.json").is_file()
    assert load_results(save_to).simulations[0].task_id == "1"
    assert not [name for name in os.environ if name.endswith("_API_KEY")]


def test_text_run_config_enforces_in_process_and_protocol() -> None:
    """FR-B1: configs must run in-process with the communication protocol enforced."""
    base: dict[str, object] = {
        "domain": "mock",
        "task_ids": ["create_task_1"],
        "agent": "unused-agent",
        "user": "unused-user",
    }
    config = text_run_config(**base)
    assert config.workers == 0
    assert config.enforce_communication_protocol is True

    with pytest.raises(ValueError, match="workers"):
        text_run_config(**base, workers=2)
    with pytest.raises(ValueError, match="enforce_communication_protocol"):
        text_run_config(**base, enforce_communication_protocol=False)

    broken = TextRunConfig(**base, workers=1)
    with pytest.raises(ValueError, match="workers"):
        run_text(broken)


def test_registration_names_are_unique_per_run() -> None:
    """FR-B1: agent registrations never collide in the process-wide registry."""
    first = unique_agent_name("airline")
    second = unique_agent_name("airline")
    assert first != second
    assert first.startswith("careagent-airline-")

    llm = FakeLLM([])
    name_one = register_agent("mock", llm)
    name_two = register_agent("mock", llm)
    assert name_one != name_two
