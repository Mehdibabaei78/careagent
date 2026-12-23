"""Contract tests pinning the tau-bench 2.0 facts listed in Appendix A.2.

Every test names the fact it encodes.  The tests import ``tau2`` directly and
run fully offline with a scripted agent and a scripted user.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

_ORIGINAL_ENV = dict(os.environ)
_OFFLINE_ENV = {
    name: value for name, value in _ORIGINAL_ENV.items() if not name.endswith("_API_KEY")
}
_OFFLINE_ENV["LOGURU_LEVEL"] = "ERROR"
_OFFLINE_ENV["PYTHONUTF8"] = "1"
os.environ.clear()
os.environ.update(_OFFLINE_ENV)

import tau2.config  # noqa: E402
from tau2.agent.base_agent import HalfDuplexAgent  # noqa: E402
from tau2.data_model.message import (  # noqa: E402
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.semantic_communication import CommunicateScoring  # noqa: E402
from tau2.data_model.simulation import (  # noqa: E402
    SimulationRun,
    TerminationReason,
    TextRunConfig,
)
from tau2.data_model.tasks import Action, RewardType  # noqa: E402
from tau2.evaluator import evaluator_nl_assertions  # noqa: E402
from tau2.orchestrator.orchestrator import DEFAULT_FIRST_AGENT_MESSAGE  # noqa: E402
from tau2.registry import registry  # noqa: E402
from tau2.runner.batch import run_domain  # noqa: E402
from tau2.runner.build import agent_domain_policy, build_agent, build_environment  # noqa: E402
from tau2.user.user_simulator import UserState  # noqa: E402
from tau2.user.user_simulator_base import HalfDuplexUser  # noqa: E402

from careagent.config import (  # noqa: E402
    DomainConfig,
    ToolConfig,
    ToolKind,
    load_domain_config,
)

os.environ.clear()
os.environ.update(_ORIGINAL_ENV)

Behavior = Callable[[Any, Any, Any], tuple[Any, Any]]


class ScriptedAgent(HalfDuplexAgent):
    """Offline agent that records what the orchestrator passes to it."""

    def __init__(
        self,
        tools: list[Any],
        domain_policy: str,
        behavior: Behavior | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(tools, domain_policy)
        self.behavior = behavior
        self.init_histories: list[list[Any]] = []
        self.received: list[Any] = []
        self.kwargs = kwargs
        self.seed: int | None = None
        self.steps = 0

    def set_seed(self, seed: int) -> None:
        self.seed = seed

    def get_init_state(self, message_history: list[Any] | None = None) -> dict[str, Any]:
        history = list(message_history or [])
        self.init_histories.append(history)
        return {"history": history, "step": 0}

    def generate_next_message(self, message: Any, state: Any) -> tuple[Any, Any]:
        self.received.append(message)
        self.steps += 1
        if self.behavior is not None:
            return self.behavior(self, message, state)
        raw = {"careagent": {"session_id": "s1", "step": self.steps}}
        reply = AssistantMessage(role="assistant", content="Ok.", raw_data=raw)
        return reply, state


class ScriptedUser(HalfDuplexUser):
    """Offline user that replays a fixed list of messages."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(instructions=kwargs.get("instructions"), tools=kwargs.get("tools"))
        self.turns = 0
        self.messages = list(kwargs.get("messages") or ["Hello, I need help.", "###STOP###"])
        self.seed: int | None = None

    def set_seed(self, seed: int) -> None:
        self.seed = seed

    def get_init_state(self, message_history: list[Any] | None = None) -> UserState:
        return UserState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message: Any, state: UserState) -> tuple[Any, UserState]:
        index = min(self.turns, len(self.messages) - 1)
        self.turns += 1
        return UserMessage(role="user", content=self.messages[index]), state


def _make_agent_cls(behavior: Behavior | None) -> type[ScriptedAgent]:
    class _ScriptedAgent(ScriptedAgent):
        def __init__(self, tools: list[Any], domain_policy: str, **kwargs: Any) -> None:
            kwargs.setdefault("behavior", behavior)
            super().__init__(tools, domain_policy, **kwargs)

    return _ScriptedAgent


def _make_user_cls(messages: tuple[str, ...]) -> type[ScriptedUser]:
    class _ScriptedUser(ScriptedUser):
        def __init__(self, **kwargs: Any) -> None:
            kwargs["messages"] = list(messages)
            super().__init__(**kwargs)

    return _ScriptedUser


def _run_once(
    tmp_path: Path,
    domain: str,
    task_ids: list[str] | None,
    *,
    behavior: Behavior | None = None,
    user_messages: tuple[str, ...] = ("Hello, I need help.", "###STOP###"),
    max_steps: int = 8,
    max_errors: int | None = None,
    enforce_protocol: bool = True,
) -> tuple[Any, dict[str, Any], list[ScriptedAgent]]:
    created: list[ScriptedAgent] = []
    agent_name = f"careagent-contract-agent-{uuid.uuid4().hex}"
    user_name = f"careagent-contract-user-{uuid.uuid4().hex}"

    def factory(tools: list[Any], domain_policy: str, **kwargs: Any) -> ScriptedAgent:
        instance = _make_agent_cls(behavior)(tools, domain_policy, **kwargs)
        created.append(instance)
        return instance

    registry.register_agent_factory(factory, name=agent_name)
    registry.register_user(_make_user_cls(user_messages), name=user_name)
    save_to = tmp_path / uuid.uuid4().hex
    extra: dict[str, Any] = {} if max_errors is None else {"max_errors": max_errors}
    config = TextRunConfig(
        domain=domain,
        task_ids=task_ids,
        agent=agent_name,
        user=user_name,
        workers=0,
        max_steps=max_steps,
        save_to=str(save_to),
        enforce_communication_protocol=enforce_protocol,
        communicate_scoring={"scorer": "substring"},
        **extra,
    )
    results = run_domain(config)
    data = json.loads((save_to / "results.json").read_text(encoding="utf-8"))
    return results, data, created


def test_fact01_half_duplex_agent_contract() -> None:
    """FR-B1 (fact 1): a HalfDuplexAgent accepts User, Tool and MultiTool messages."""
    agent = ScriptedAgent(tools=[], domain_policy="")
    assert isinstance(agent, HalfDuplexAgent)
    agent.set_seed(123)
    assert agent.seed == 123
    state = agent.get_init_state()
    assert state == {"history": [], "step": 0}
    assert agent.init_histories == [[]]

    user_message = UserMessage(role="user", content="hi")
    tool_message = ToolMessage(id="call_1", role="tool", content="{}")
    multi_message = MultiToolMessage(role="tool", tool_messages=[tool_message])
    for message in (user_message, tool_message, multi_message):
        reply, returned_state = agent.generate_next_message(message, state)
        assert isinstance(reply, AssistantMessage)
        assert returned_state is state
        assert reply.raw_data == {"careagent": {"session_id": "s1", "step": agent.steps}}
    assert agent.received == [user_message, tool_message, multi_message]

    history = [AssistantMessage(role="assistant", content="hello")]
    restored = agent.get_init_state(history)
    assert restored == {"history": history, "step": 0}


def test_fact02_text_and_tool_call_together_is_agent_error(tmp_path: Path) -> None:
    """FR-B1 (fact 2): a reply with both text and a tool call ends as agent_error with reward 0."""

    def both(agent: Any, message: Any, state: Any) -> tuple[Any, Any]:
        reply = AssistantMessage(
            role="assistant",
            content="Hello",
            tool_calls=[ToolCall(id="c1", name="get_users", arguments={})],
        )
        return reply, state

    results, data, _ = _run_once(tmp_path, "mock", ["create_task_1"], behavior=both)
    sim = results.simulations[0]
    assert sim.termination_reason == TerminationReason.AGENT_ERROR
    assert sim.reward_info is not None
    assert sim.reward_info.reward == 0.0
    assert sim.reward_info.reward_basis is None
    assert sim.agent_cost is None
    assert [message.role for message in sim.messages] == ["assistant", "user", "assistant"]
    mixed = sim.messages[2]
    assert mixed.content == "Hello"
    assert [call.name for call in mixed.tool_calls] == ["get_users"]
    assert sim.reward_info.info is not None
    assert "agent_error" in sim.reward_info.info["note"]

    payload = data["simulations"][0]
    assert payload["termination_reason"] == "agent_error"
    assert payload["reward_info"]["reward"] == 0.0
    assert payload["reward_info"]["reward_basis"] is None
    assert "agent_error" in payload["reward_info"]["info"]["note"]
    assert payload["agent_cost"] is None

    fields = TextRunConfig.model_fields
    assert fields["enforce_communication_protocol"].default is False
    assert fields["communicate_scoring"].default_factory is not None


def test_fact03_factory_signature_and_domain_policy() -> None:
    """FR-B1 (fact 3): the factory gets tools, domain_policy and kwargs without the domain name."""
    observed: dict[str, Any] = {}

    class ProbeAgent(ScriptedAgent):
        def __init__(self, tools: list[Any], domain_policy: str, **kwargs: Any) -> None:
            observed.update(
                tools=[tool.name for tool in tools],
                domain_policy=domain_policy,
                kwargs=kwargs,
            )
            super().__init__(tools, domain_policy, **kwargs)

    env = build_environment("airline")
    tasks = registry.get_tasks_loader("airline")("base")
    task = tasks[0]
    agent_name = f"careagent-contract-probe-{uuid.uuid4().hex}"
    registry.register_agent_factory(ProbeAgent, name=agent_name)

    agent = build_agent(
        agent_name,
        env,
        llm="some-model",
        llm_args={"temperature": 0},
        task=task,
    )

    assert type(agent) is ProbeAgent
    assert isinstance(agent, ScriptedAgent)
    assert set(observed["kwargs"]) == {
        "audio_native_config",
        "audio_taps_dir",
        "llm",
        "llm_args",
        "task",
    }
    assert "domain" not in observed["kwargs"]
    assert observed["kwargs"]["llm"] == "some-model"
    assert observed["kwargs"]["llm_args"] == {"temperature": 0}
    assert observed["kwargs"]["task"] == task
    assert task.id == "0"
    assert len(observed["tools"]) == 14
    assert observed["tools"] == [tool.name for tool in env.get_tools()]
    assert observed["domain_policy"] == env.get_policy()
    assert observed["domain_policy"] == agent_domain_policy(env, "", language="en")
    assert env.get_domain_name() == "airline"


def test_fact04_duplicate_registration_raises() -> None:
    """FR-B1 (fact 4): registering a duplicate agent or user name raises ValueError/TypeError."""
    fresh_name = f"careagent-contract-user-{uuid.uuid4().hex}"
    registry.register_user(_make_user_cls(("Hello", "###STOP###")), name=fresh_name)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_user(_make_user_cls(("Hello", "###STOP###")), name=fresh_name)

    class NotAUser:
        pass

    with pytest.raises(TypeError, match="must implement HalfDuplexUser or FullDuplexUser"):
        registry.register_user(NotAUser, name=f"careagent-contract-bad-{uuid.uuid4().hex}")

    factory_name = f"careagent-contract-factory-{uuid.uuid4().hex}"
    registry.register_agent_factory(ScriptedAgent, name=factory_name)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_agent_factory(ScriptedAgent, name=factory_name)
    assert registry.get_agent_factory(f"x-nope-{uuid.uuid4().hex}") is None


def test_fact05_splits_and_task_counts() -> None:
    """FR-B1 (fact 5): split sizes match and telecom without a split has 2,285 tasks."""
    expected = {
        "airline": {"train": 30, "test": 20, "base": 50},
        "retail": {"train": 74, "test": 40, "base": 114},
        "telecom": {"small": 20, "train": 74, "test": 40, "full": 2285, "base": 114},
    }
    for domain, splits in expected.items():
        splits_loader = registry.get_task_splits_loader(domain)
        assert splits_loader is not None
        assert {name: len(ids) for name, ids in splits_loader().items()} == splits
        assert len(registry.get_tasks_loader(domain)("base")) == splits["base"]
    assert len(registry.get_tasks_loader("telecom")(None)) == 2285


def test_fact06_reward_basis_by_domain() -> None:
    """FR-B1 (fact 6): the reward basis mix per domain matches the recorded benchmark facts."""
    expected = {
        "airline": {("COMMUNICATE", "DB"): 50},
        "retail": {("DB", "NL_ASSERTION"): 112, ("DB",): 2},
        "telecom": {("ENV_ASSERTION",): 94, ("ACTION", "ENV_ASSERTION"): 20},
        "mock": {
            ("COMMUNICATE", "DB"): 6,
            ("DB", "ENV_ASSERTION"): 1,
            ("ENV_ASSERTION",): 1,
            ("ACTION", "DB", "ENV_ASSERTION"): 1,
            ("ACTION", "DB"): 1,
        },
    }
    for domain, counts in expected.items():
        tasks = registry.get_tasks_loader(domain)("base")
        actual: Counter[tuple[str, ...]] = Counter()
        for task in tasks:
            criteria = task.evaluation_criteria
            assert criteria is not None
            basis = criteria.reward_basis or []
            actual[tuple(sorted(RewardType(item).value for item in basis))] += 1
        assert dict(actual) == counts
    telecom_bases = {
        tuple(
            sorted(RewardType(item).value for item in (task.evaluation_criteria.reward_basis or []))
        )
        for task in registry.get_tasks_loader("telecom")("base")
    }
    assert all("NL_ASSERTION" not in basis for basis in telecom_bases)


def test_fact07_reference_actions_and_mock_tool_results() -> None:
    """FR-B1 (fact 7): reference actions replay on a fresh mock env and hash deterministically."""
    tasks = registry.get_tasks_loader("mock")("base")
    task = next(task for task in tasks if task.id == "create_task_1")
    assert task.initial_state is None
    criteria = task.evaluation_criteria
    assert criteria is not None
    assert criteria.actions == [
        Action(
            action_id="create_1",
            requestor="assistant",
            name="create_task",
            arguments={"user_id": "user_1", "title": "Important Meeting"},
            info="Create a new task for the meeting",
            compare_args=None,
        )
    ]
    assert criteria.nl_assertions == ["The agent confirmed the task was created successfully"]

    fresh = build_environment("mock")
    assert fresh.get_db_hash() == (
        "107f83a70b7bf4f616e283b0b0b8451346fe7681173398d4498a1ec15c5fdfc6"
    )
    created = fresh.get_response(
        ToolCall(
            id="call_1",
            name="create_task",
            arguments={"user_id": "user_1", "title": "Important Meeting"},
        )
    )
    assert created.error is False
    assert json.loads(created.content) == {
        "task_id": "task_2",
        "title": "Important Meeting",
        "description": None,
        "status": "pending",
    }
    assert fresh.get_db_hash() == (
        "3b82583d5c026d816c5a32430fb3ab8d42b72ec2b91cd5cafaab817e0e05b00c"
    )

    users = fresh.get_response(ToolCall(id="call_2", name="get_users", arguments={}))
    assert users.error is False
    assert json.loads(users.content) == [
        {"user_id": "user_1", "name": "Test User", "tasks": ["task_1", "task_2"]}
    ]
    assert fresh.get_db_hash() == (
        "3b82583d5c026d816c5a32430fb3ab8d42b72ec2b91cd5cafaab817e0e05b00c"
    )

    completed = fresh.get_response(
        ToolCall(
            id="call_3",
            name="update_task_status",
            arguments={"task_id": "task_2", "status": "completed"},
        )
    )
    assert completed.error is False
    assert json.loads(completed.content) == {
        "task_id": "task_2",
        "title": "Important Meeting",
        "description": None,
        "status": "completed",
    }
    assert fresh.get_db_hash() == (
        "d567365c84c6679ae86717811944cf25d78da4439a9cb156aadca29c4ecfb7f3"
    )

    other = build_environment("mock")
    completed_task_1 = other.get_response(
        ToolCall(
            id="call_1",
            name="update_task_status",
            arguments={"task_id": "task_1", "status": "completed"},
        )
    )
    assert completed_task_1.error is False
    assert json.loads(completed_task_1.content) == {
        "task_id": "task_1",
        "title": "Test task",
        "description": "A test task",
        "status": "completed",
    }
    assert other.get_db_hash() == (
        "b1f6b69753e521e81879e1da10df1e641e6d749b9eb2b69669f643d179e2e548"
    )


def test_fact08_scripted_runs_offline_for_airline_and_telecom(tmp_path: Path) -> None:
    """FR-B1 (fact 8): scripted runs reach USER_STOP offline for airline and telecom."""

    def fixed(agent: Any, message: Any, state: Any) -> tuple[Any, Any]:
        return AssistantMessage(role="assistant", content="I can help with that."), state

    airline_results, airline_data, _ = _run_once(
        tmp_path, "airline", ["0"], behavior=fixed, max_steps=6
    )
    sim = airline_results.simulations[0]
    assert sim.termination_reason == TerminationReason.USER_STOP
    assert sim.reward_info is not None
    assert sim.reward_info.reward == 1.0
    assert sim.reward_info.reward_basis == [RewardType.DB, RewardType.COMMUNICATE]
    assert len(sim.messages) == 4
    assert sim.messages[0].content == "Hi! How can I help you today?"
    assert sim.messages[1].content == "Hello, I need help."
    assert sim.messages[2].content == "I can help with that."
    assert sim.messages[3].content == "###STOP###"
    airline_payload = airline_data["simulations"][0]
    assert airline_payload["termination_reason"] == "user_stop"
    assert airline_payload["reward_info"]["reward"] == 1.0
    assert airline_payload["reward_info"]["reward_basis"] == ["DB", "COMMUNICATE"]

    telecom_tasks = registry.get_tasks_loader("telecom")("base")
    first_id = telecom_tasks[0].id
    expected_id = (
        "[mobile_data_issue]airplane_mode_on|user_abroad_roaming_enabled_off[PERSONA:None]"
    )
    assert first_id == expected_id
    telecom_results, telecom_data, _ = _run_once(
        tmp_path, "telecom", [first_id], behavior=fixed, max_steps=6
    )
    telecom_sim = telecom_results.simulations[0]
    assert telecom_sim.termination_reason == TerminationReason.USER_STOP
    assert telecom_sim.reward_info is not None
    assert telecom_sim.reward_info.reward == 0.0
    assert telecom_sim.reward_info.reward_basis == [RewardType.ENV_ASSERTION]
    assert len(telecom_sim.messages) == 4
    telecom_payload = telecom_data["simulations"][0]
    assert telecom_payload["termination_reason"] == "user_stop"
    assert telecom_payload["reward_info"]["reward"] == 0.0
    assert telecom_payload["reward_info"]["reward_basis"] == ["ENV_ASSERTION"]


def test_fact09_default_models_and_judges() -> None:
    """FR-B1 (fact 9): default judge and simulator model constants match Appendix A.2."""
    assert tau2.config.DEFAULT_SEMANTIC_COMMUNICATE_MODEL == "gpt-5.5"
    assert tau2.config.DEFAULT_SEMANTIC_COMMUNICATE_MODEL_ARGS == {"reasoning_effort": "low"}
    assert tau2.config.DEFAULT_LLM_NL_ASSERTIONS == "gpt-5.4-mini-2026-03-17"
    assert evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS == "gpt-5.4-mini-2026-03-17"
    assert tau2.config.DEFAULT_LLM_USER == "gpt-4.1-2025-04-14"
    assert tau2.config.DEFAULT_LLM_AGENT == "gpt-4.1-2025-04-14"
    assert tau2.config.DEFAULT_MAX_STEPS == 200
    assert tau2.config.DEFAULT_MAX_ERRORS == 10
    assert tau2.config.DEFAULT_SEED == 300
    assert not hasattr(tau2.config, "DEFAULT_LLM_JUDGE")
    assert CommunicateScoring(scorer="substring").judge is None


def test_fact10_simulation_run_agent_cost_is_none() -> None:
    """FR-B1 (fact 10): SimulationRun.agent_cost defaults to None in batch runs."""
    assert SimulationRun.model_fields["agent_cost"].default is None


def test_fact11_raw_data_survives_into_results_json(tmp_path: Path) -> None:
    """FR-B1 (fact 11): raw_data on an AssistantMessage is preserved in results.json."""
    results, data, created = _run_once(tmp_path, "mock", ["create_task_1"], max_steps=4)
    sim = results.simulations[0]
    assert sim.termination_reason == TerminationReason.USER_STOP
    assert sim.reward_info is not None
    assert sim.reward_info.reward == 0.0
    assert len(sim.messages) == 4
    assert sim.messages[0].content == "Hi! How can I help you today?"
    assert sim.messages[1].content == "Hello, I need help."
    assert sim.messages[2].content == "Ok."
    assert sim.messages[2].raw_data == {"careagent": {"session_id": "s1", "step": 1}}
    assert sim.messages[3].content == "###STOP###"
    assert sim.agent_cost is None

    payload = data["simulations"][0]
    assert payload["termination_reason"] == "user_stop"
    assert payload["messages"][2]["raw_data"] == {"careagent": {"session_id": "s1", "step": 1}}
    assert payload["agent_cost"] is None
    assert created[0].init_histories[0][0].content == "Hi! How can I help you today?"
    assert created[0].seed is not None


def _consecutive_errors_behavior(agent: Any, message: Any, state: Any) -> tuple[Any, Any]:
    if isinstance(message, UserMessage):
        bad_call = ToolCall(
            id="c1",
            name="create_task",
            arguments={"user_id": "no_such_user", "title": "x"},
        )
        return AssistantMessage(role="assistant", tool_calls=[bad_call]), state
    if isinstance(message, ToolMessage) and agent.steps == 2:
        second_call = ToolCall(
            id="c2",
            name="create_task",
            arguments={"user_id": "no_such_user", "title": "y"},
        )
        return AssistantMessage(role="assistant", tool_calls=[second_call]), state
    return AssistantMessage(role="assistant", content="Done."), state


def _interleaved_errors_behavior(agent: Any, message: Any, state: Any) -> tuple[Any, Any]:
    if isinstance(message, UserMessage):
        first_call = ToolCall(
            id="c1",
            name="create_task",
            arguments={"user_id": "nobody", "title": "x"},
        )
        return AssistantMessage(role="assistant", tool_calls=[first_call]), state
    if isinstance(message, ToolMessage):
        if agent.steps == 2:
            lookup = ToolCall(id="c2", name="get_users", arguments={})
            return AssistantMessage(role="assistant", tool_calls=[lookup]), state
        if agent.steps == 3:
            third_call = ToolCall(
                id="c3",
                name="create_task",
                arguments={"user_id": "nobody", "title": "z"},
            )
            return AssistantMessage(role="assistant", tool_calls=[third_call]), state
    return AssistantMessage(role="assistant", content="Done."), state


def test_fact12_errors_accumulate_across_the_run(tmp_path: Path) -> None:
    """FR-B1 (fact 12): max_errors counts every tool error, even across successes."""
    results, data, _ = _run_once(
        tmp_path,
        "mock",
        ["create_task_1"],
        behavior=_consecutive_errors_behavior,
        max_steps=10,
        max_errors=2,
    )
    sim = results.simulations[0]
    assert sim.termination_reason == TerminationReason.TOO_MANY_ERRORS
    assert sim.reward_info is not None
    assert sim.reward_info.reward == 0.0
    assert sim.reward_info.reward_basis is None
    assert len(sim.messages) == 6
    assert sim.messages[3].content == "Error: User no_such_user not found"
    payload = data["simulations"][0]
    assert payload["termination_reason"] == "too_many_errors"
    assert payload["reward_info"]["reward_basis"] is None
    assert payload["reward_info"]["info"]["note"] == (
        "Simulation terminated prematurely. Termination reason: too_many_errors"
    )

    interleaved_results, interleaved_data, _ = _run_once(
        tmp_path,
        "mock",
        ["create_task_1"],
        behavior=_interleaved_errors_behavior,
        max_steps=10,
        max_errors=2,
    )
    interleaved = interleaved_results.simulations[0]
    assert interleaved.termination_reason == TerminationReason.TOO_MANY_ERRORS
    assert len(interleaved.messages) == 8
    assert interleaved.messages[2].tool_calls is not None
    assert interleaved.messages[2].tool_calls[0].name == "create_task"
    assert interleaved.messages[3].error is True
    assert interleaved.messages[3].content == "Error: User nobody not found"
    assert interleaved.messages[4].tool_calls is not None
    assert interleaved.messages[4].tool_calls[0].name == "get_users"
    assert interleaved.messages[5].error is False
    assert interleaved.messages[5].content.startswith('[{"user_id": "user_1"')
    assert interleaved.messages[6].tool_calls is not None
    assert interleaved.messages[6].tool_calls[0].name == "create_task"
    assert interleaved.messages[7].error is True
    assert interleaved.messages[7].content == "Error: User nobody not found"
    assert interleaved_data["simulations"][0]["termination_reason"] == "too_many_errors"


def test_fact13_conversation_starts_with_fixed_greeting(tmp_path: Path) -> None:
    """FR-B1 (fact 13): the greeting arrives in history; the first message is from the user."""
    results, _, created = _run_once(tmp_path, "mock", ["create_task_1"], max_steps=4)
    sim = results.simulations[0]
    greeting = sim.messages[0]
    assert greeting.role == "assistant"
    expected = "Hi! How can I help you today?"
    assert greeting.content == DEFAULT_FIRST_AGENT_MESSAGE.content == expected
    assert created[0].init_histories[0][0].role == "assistant"
    assert created[0].init_histories[0][0].content == "Hi! How can I help you today?"
    assert isinstance(created[0].received[0], UserMessage)
    assert created[0].seed is not None


def test_fact14_tool_result_shapes_and_errors() -> None:
    """FR-B1 (fact 14): results are JSON or text; errors start with Error: and error=True."""
    airline = build_environment("airline")
    landed = airline.get_response(
        ToolCall(
            id="call_1",
            name="get_flight_status",
            arguments={"flight_number": "HAT001", "date": "2024-05-15"},
        )
    )
    assert landed.error is False
    assert landed.content == "landed"

    missing_user = airline.get_response(
        ToolCall(id="call_2", name="get_user_details", arguments={"user_id": "nobody"})
    )
    assert missing_user.error is True
    assert missing_user.content == "Error: User nobody not found"

    missing_reservation = airline.get_response(
        ToolCall(
            id="call_3",
            name="get_reservation_details",
            arguments={"reservation_id": "ZZZZZZ"},
        )
    )
    assert missing_reservation.error is True
    assert missing_reservation.content == "Error: Reservation ZZZZZZ not found"

    telecom = build_environment("telecom")
    usage = telecom.get_response(
        ToolCall(
            id="call_4",
            name="get_data_usage",
            arguments={"customer_id": "C1001", "line_id": "L1001"},
        )
    )
    assert usage.error is False
    assert json.loads(usage.content) == {
        "line_id": "L1001",
        "data_used_gb": "3.2",
        "data_limit_gb": "5.0",
        "data_refueling_gb": "0.0",
        "cycle_end_date": "2025-02-28",
    }


_KIND_TO_TAU2 = {
    ToolKind.READ: "read",
    ToolKind.WRITE: "write",
    ToolKind.GENERIC: "generic",
    ToolKind.TRANSFER: "generic",
}

_EXPECTED_TOOL_NAMES = {
    "airline": (
        "book_reservation",
        "calculate",
        "cancel_reservation",
        "get_flight_status",
        "get_reservation_details",
        "get_user_details",
        "list_all_airports",
        "search_direct_flight",
        "search_onestop_flight",
        "send_certificate",
        "transfer_to_human_agents",
        "update_reservation_baggages",
        "update_reservation_flights",
        "update_reservation_passengers",
    ),
    "retail": (
        "calculate",
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "find_user_id_by_email",
        "find_user_id_by_name_zip",
        "get_item_details",
        "get_order_details",
        "get_product_details",
        "get_user_details",
        "list_all_product_types",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
        "transfer_to_human_agents",
    ),
    "telecom": (
        "disable_roaming",
        "enable_roaming",
        "get_bills_for_customer",
        "get_customer_by_id",
        "get_customer_by_name",
        "get_customer_by_phone",
        "get_data_usage",
        "get_details_by_id",
        "refuel_data",
        "resume_line",
        "send_payment_request",
        "suspend_line",
        "transfer_to_human_agents",
    ),
    "mock": (
        "create_task",
        "get_users",
        "transfer_to_human_agents",
        "update_task_status",
    ),
}


def test_fact15_tool_kinds_match_domain_yaml(repo_root: Path) -> None:
    """FR-B1 (fact 15): YAML tool kinds match tau2 tool_type and schemas omit kinds."""
    for domain, server_names in _EXPECTED_TOOL_NAMES.items():
        config = load_domain_config(domain, repo_root / "config" / "domains" / f"{domain}.yaml")
        env = build_environment(domain)
        tool_names = tuple(sorted(tool.name for tool in env.get_tools()))
        assert tool_names == server_names
        assert set(config.tools) == set(server_names)
        assert len(config.tools) == len(server_names)
        for name in server_names:
            expected = _KIND_TO_TAU2[config.tool_kind(name)]
            assert env.tools.tool_type(name).value == expected

        first_schema = env.get_tools()[0].openai_schema
        assert isinstance(first_schema, dict)
        assert set(first_schema) == {"type", "function"}
        assert set(first_schema["function"]) == {"name", "description", "parameters"}
        assert "kind" not in first_schema["function"]

    undeclared = DomainConfig(
        domain="mock",
        tools={"get_users": ToolConfig(kind=ToolKind.READ)},
        rules={},
    )
    assert undeclared.tool_kind("never_declared") == ToolKind.WRITE


def test_fact16_tau2_crashes_without_utf8_mode(repo_root: Path) -> None:
    """FR-B1 (fact 16): tau2 printing arrows fails with UnicodeEncodeError sans UTF-8."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.endswith("_API_KEY") and name != "PYTHONIOENCODING"
    }
    env["PYTHONUTF8"] = "0"
    env["LOGURU_LEVEL"] = "ERROR"
    script = (
        "import sys\n"
        "enc = sys.stdout.encoding\n"
        "print('ENC=' + repr(enc))\n"
        "try:\n"
        "    chr(0x2192).encode(enc or 'ascii')\n"
        "except Exception:\n"
        "    pass\n"
        "else:\n"
        "    print('ENCODABLE')\n"
        "    raise SystemExit(0)\n"
        "from tau2.utils.display import ConsoleDisplay\n"
        "from tau2.data_model.simulation import TextRunConfig\n"
        "ConsoleDisplay.display_run_config(TextRunConfig(domain='mock'))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        timeout=60,
    )
    output = (done.stdout + done.stderr).decode("utf-8", errors="replace")
    assert "ENC=" in output
    if "ENCODABLE" in output:
        pytest.skip("stdout encoding can encode the arrow, so the crash cannot be reproduced")
    assert done.returncode != 0
    assert "UnicodeEncodeError" in output


def test_fact17_policy_time_is_fixed(repo_root: Path) -> None:
    """FR-B1 (fact 17): airline and telecom policy times are fixed; retail has no stated time."""
    airline = load_domain_config("airline", repo_root / "config" / "domains" / "airline.yaml")
    telecom = load_domain_config("telecom", repo_root / "config" / "domains" / "telecom.yaml")
    retail = load_domain_config("retail", repo_root / "config" / "domains" / "retail.yaml")
    assert airline.policy_time is not None
    assert (airline.policy_time.year, airline.policy_time.month, airline.policy_time.day) == (
        2024,
        5,
        15,
    )
    assert (airline.policy_time.hour, airline.policy_time.minute) == (15, 0)
    assert telecom.policy_time is not None
    assert (telecom.policy_time.year, telecom.policy_time.month, telecom.policy_time.day) == (
        2025,
        2,
        25,
    )
    assert (telecom.policy_time.hour, telecom.policy_time.minute) == (12, 8)
    assert retail.policy_time is None

    airline_policy = build_environment("airline").get_policy()
    assert "The current time is 2024-05-15 15:00:00 EST." in airline_policy
    telecom_policy = build_environment("telecom").get_policy()
    assert "The current time is 2025-02-25 12:08:00 EST." in telecom_policy
    retail_policy = build_environment("retail").get_policy()
    assert "current time" not in retail_policy.lower()


def test_fact19_mock_domain_defaults(repo_root: Path) -> None:
    """FR-B1 (fact 19): mock has two write tools with approval never and a default split."""
    config = load_domain_config("mock", repo_root / "config" / "domains" / "mock.yaml")
    for name in ("create_task", "update_task_status"):
        assert config.tools[name].kind == ToolKind.WRITE
        assert config.tools[name].approval == "never"
    env = build_environment("mock")
    for name in ("create_task", "update_task_status"):
        assert env.tools.tool_type(name).value == "write"

    run_config = TextRunConfig(domain="mock")
    assert run_config.domain == "mock"
    assert run_config.task_set_name is None
    assert run_config.task_split_name == "base"
    assert run_config.task_ids is None
