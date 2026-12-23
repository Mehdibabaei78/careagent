"""End-to-end offline run of the mock domain through ``run_domain``.

No API key is present: the agent and the user are scripted and the
communicate scorer is the substring matcher.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import pytest

for _name in list(os.environ):
    if _name.endswith("_API_KEY"):
        del os.environ[_name]
os.environ["LOGURU_LEVEL"] = "ERROR"
os.environ["PYTHONUTF8"] = "1"

from tau2.agent.base_agent import HalfDuplexAgent  # noqa: E402
from tau2.data_model.message import (  # noqa: E402
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.simulation import TerminationReason, TextRunConfig  # noqa: E402
from tau2.registry import registry  # noqa: E402
from tau2.runner.batch import run_domain  # noqa: E402
from tau2.user.user_simulator import UserState  # noqa: E402
from tau2.user.user_simulator_base import HalfDuplexUser  # noqa: E402

pytestmark = pytest.mark.e2e


class ScriptedAgent(HalfDuplexAgent):
    """Create the task on the first user turn, then confirm in plain text."""

    def __init__(self, tools: list[Any], domain_policy: str, **kwargs: Any) -> None:
        super().__init__(tools, domain_policy)

    def set_seed(self, seed: int) -> None:
        return None

    def get_init_state(self, message_history: list[Any] | None = None) -> dict[str, Any]:
        return {"history": list(message_history or []), "step": 0}

    def generate_next_message(self, message: Any, state: Any) -> tuple[Any, Any]:
        if isinstance(message, UserMessage):
            call = ToolCall(
                id="call_1",
                name="create_task",
                arguments={"user_id": "user_1", "title": "Important Meeting"},
            )
            return AssistantMessage(role="assistant", tool_calls=[call]), state
        if isinstance(message, ToolMessage | MultiToolMessage):
            return (
                AssistantMessage(
                    role="assistant",
                    content="The task was created successfully.",
                ),
                state,
            )
        return AssistantMessage(role="assistant", content="Done."), state


class ScriptedUser(HalfDuplexUser):
    """Ask for the task, then stop."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            instructions=kwargs.get("instructions"),
            tools=kwargs.get("tools"),
        )
        self.turns = 0

    def set_seed(self, seed: int) -> None:
        return None

    def get_init_state(self, message_history: list[Any] | None = None) -> UserState:
        return UserState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message: Any, state: UserState) -> tuple[Any, UserState]:
        self.turns += 1
        if self.turns == 1:
            text = "Create a task called Important Meeting for user_1."
        else:
            text = "###STOP###"
        return UserMessage(role="user", content=text), state


def test_mock_create_task_offline_scores_one(tmp_path: Path) -> None:
    """FR-B1: without API keys, the scripted mock run scores reward 1.0 and writes results."""
    for name in list(os.environ):
        if name.endswith("_API_KEY"):
            del os.environ[name]

    suffix = uuid.uuid4().hex
    agent_name = f"scripted-agent-{suffix}"
    user_name = f"scripted-user-{suffix}"
    registry.register_agent_factory(ScriptedAgent, name=agent_name)
    registry.register_user(ScriptedUser, name=user_name)

    save_to = tmp_path / "tau2out"
    config = TextRunConfig(
        domain="mock",
        task_ids=["create_task_1"],
        agent=agent_name,
        user=user_name,
        workers=0,
        max_steps=10,
        save_to=str(save_to),
        enforce_communication_protocol=True,
        communicate_scoring={"scorer": "substring"},
    )

    results = run_domain(config)

    simulation = results.simulations[0]
    assert simulation.termination_reason == TerminationReason.USER_STOP
    assert simulation.reward_info is not None
    assert simulation.reward_info.reward == 1.0
    assert (save_to / "results.json").is_file()
    assert not [name for name in os.environ if name.endswith("_API_KEY")]
