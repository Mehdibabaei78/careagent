"""Unit tests for the τ-bench 2.0 agent adapter (T1.7)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from tau2.agent.base_agent import AgentError
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from careagent.adapters.llm_fake import FakeLLM, call, say
from careagent.adapters.tau2 import (
    CareAgentTau2Agent,
    Tau2AgentState,
    make_agent_factory,
    tool_spec_from_tau2,
)
from careagent.adapters.tau2.adapter import (
    _NoApprovals,
    _resolve_domain_config,
    _to_tau2_message,
)
from careagent.config import DomainConfig, ToolConfig, ToolKind
from careagent.core.errors import LLMUnavailable, SchemaValidationError
from careagent.core.history import wrap_customer, wrap_tool_result
from careagent.core.models import (
    AgentState,
    ApprovalRequest,
    AssistantMessageItem,
    AwaitApproval,
    CallTool,
    ConfirmationState,
    Counters,
    FactStoreData,
    Fail,
    Respond,
    ToolResultItem,
    ToolReturned,
    Usage,
    UserMessageItem,
)
from careagent.core.ports import NullTrace

POLICY = "POLICY:\n- Never cancel a flown ticket.\n- Confirm before refunds."

USER_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {"user_id": {"type": "string"}},
    "required": ["user_id"],
    "additionalProperties": False,
}


class _FakeTool:
    """Minimal stand-in for a τ-bench environment tool."""

    def __init__(
        self,
        name: str,
        description: str = "A tool.",
        parameters: dict[str, Any] | None = None,
        *,
        schema: Any = None,
    ) -> None:
        self.name = name
        if schema is not None:
            self.openai_schema = schema
        else:
            self.openai_schema = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": (
                        parameters
                        if parameters is not None
                        else {"type": "object", "properties": {}, "additionalProperties": False}
                    ),
                },
            }


class _BareTool:
    def __init__(self, name: Any, schema: Any) -> None:
        self.name = name
        self.openai_schema = schema


class _Exploding:
    """Object whose every attribute access fails the test."""

    def __init__(self, label: str) -> None:
        self._label = label

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"factory must not read {self._label}.{name}")


def _config(domain: str = "mock", **tools: ToolKind) -> DomainConfig:
    return DomainConfig(
        domain=domain,
        tools={name: ToolConfig(kind=kind) for name, kind in tools.items()},
    )


def _default_config(domain: str = "mock") -> DomainConfig:
    return _config(domain, get_user=ToolKind.READ, create_task=ToolKind.WRITE)


def _default_tools() -> list[_FakeTool]:
    return [_FakeTool("get_user", parameters=USER_PARAMS), _FakeTool("create_task")]


def _agent(
    replies: list[Any],
    *,
    tools: list[Any] | None = None,
    domain: str = "mock",
    domain_config: DomainConfig | None = None,
    **kwargs: Any,
) -> tuple[CareAgentTau2Agent, FakeLLM]:
    llm = FakeLLM(replies)
    agent = CareAgentTau2Agent(
        tools if tools is not None else _default_tools(),
        POLICY,
        domain=domain,
        llm=llm,
        domain_config=domain_config if domain_config is not None else _default_config(domain),
        **kwargs,
    )
    return agent, llm


def _empty_state() -> AgentState:
    return AgentState(
        session_id="s1",
        domain="mock",
        history=[],
        facts=FactStoreData(),
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )


def _tool_history() -> tuple[AssistantMessage, ToolMessage]:
    assistant = AssistantMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ToolCall(
                id="call_9",
                name="get_user",
                arguments={"user_id": "u1", "thought": "look up the user"},
            )
        ],
    )
    result = ToolMessage(id="call_9", role="tool", content='{"name": "Ada"}', requestor="assistant")
    return assistant, result


# ---------------------------------------------------------------------------
# tool_spec_from_tau2
# ---------------------------------------------------------------------------


def test_tool_spec_maps_schema_and_domain_kind() -> None:
    parameters = {
        "type": "object",
        "properties": {"user_id": {"type": "string"}},
        "required": ["user_id"],
        "$defs": {"Nested": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    }
    tool = _FakeTool("get_user", "Look up a user.", parameters)
    config = _config("mock", get_user=ToolKind.READ)

    spec = tool_spec_from_tau2(tool, config)

    assert spec.name == "get_user"
    assert spec.description == "Look up a user."
    assert spec.parameters == parameters
    assert spec.kind is ToolKind.READ
    spec.parameters["properties"]["user_id"]["type"] = "integer"
    assert tool.openai_schema["function"]["parameters"]["properties"]["user_id"]["type"] == (
        "string"
    )


def test_tool_spec_undeclared_tool_defaults_to_write() -> None:
    config = _config("mock", get_user=ToolKind.READ)
    spec = tool_spec_from_tau2(_FakeTool("mystery"), config)
    assert spec.kind is ToolKind.WRITE


def test_tool_spec_rejects_malformed_tools() -> None:
    config = _config("mock")
    bad_tools = [
        _BareTool("", {"type": "function", "function": {"name": ""}}),
        _BareTool("get_user", "not-a-mapping"),
        _BareTool("get_user", {"type": "function"}),
        _BareTool(
            "get_user",
            {"type": "function", "function": {"name": "other", "parameters": {}}},
        ),
        _BareTool(
            "get_user",
            {
                "type": "function",
                "function": {"name": "get_user", "description": 3, "parameters": {}},
            },
        ),
        _BareTool(
            "get_user",
            {
                "type": "function",
                "function": {"name": "get_user", "description": "ok", "parameters": []},
            },
        ),
        object(),
    ]
    for tool in bad_tools:
        with pytest.raises(SchemaValidationError):
            tool_spec_from_tau2(tool, config)


def test_agent_rejects_domain_tool_declaring_thought() -> None:
    tool = _FakeTool(
        "get_user",
        parameters={"type": "object", "properties": {"thought": {"type": "string"}}},
    )
    with pytest.raises(SchemaValidationError):
        CareAgentTau2Agent(
            [tool],
            POLICY,
            domain="mock",
            llm=FakeLLM(),
            domain_config=_default_config(),
        )


def test_agent_rejects_domain_tool_named_respond_to_user() -> None:
    with pytest.raises(SchemaValidationError):
        CareAgentTau2Agent(
            [_FakeTool("respond_to_user")],
            POLICY,
            domain="mock",
            llm=FakeLLM(),
            domain_config=_default_config(),
        )


# ---------------------------------------------------------------------------
# Prompt binding and outgoing messages
# ---------------------------------------------------------------------------


def test_first_turn_binds_policy_and_injects_thought() -> None:
    agent, llm = _agent([say("Hello, how can I help?")])
    state = agent.get_init_state()

    message, returned_state = agent.generate_next_message(UserMessage.text("Hi"), state)

    assert returned_state is state
    assert isinstance(returned_state, Tau2AgentState)
    assert message.role == "assistant"
    assert message.content == "Hello, how can I help?"
    assert message.tool_calls is None
    assert len(llm.requests) == 1
    request = llm.requests[0]
    assert POLICY in request.system_prompt
    assert request.model == "fake"
    names = [tool["function"]["name"] for tool in request.tools]
    assert names == ["get_user", "create_task", "respond_to_user"]
    for tool in request.tools:
        function = tool["function"]
        properties = function["parameters"]["properties"]
        assert next(iter(properties)) == "thought"
        assert "thought" in function["parameters"]["required"]


def test_generate_next_message_text_carries_correlation_and_usage() -> None:
    """FR-O5: emitted messages carry raw_data.careagent with session_id and step."""
    usage = Usage(input_tokens=12, output_tokens=4, cost_usd=0.002)
    agent, _ = _agent([say("All set.", usage=usage)])
    state = agent.get_init_state()

    message, _ = agent.generate_next_message(UserMessage.text("Help me"), state)

    assert message.content == "All set."
    assert message.tool_calls is None
    assert message.cost == pytest.approx(0.002)
    assert message.usage == {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
    assert message.raw_data == {
        "careagent": {"session_id": state.agent_state.session_id, "step": 1}
    }
    assert state.agent_state.step == 1


def test_generate_next_message_tool_call_strips_thought() -> None:
    trace = NullTrace()
    usage = Usage(input_tokens=8, output_tokens=3, cost_usd=0.001)
    agent, _ = _agent(
        [call("get_user", {"user_id": "u1", "thought": "  need the user  "}, usage=usage)],
        trace=trace,
    )
    state = agent.get_init_state()

    message, _ = agent.generate_next_message(UserMessage.text("Who am I?"), state)

    assert message.content is None
    assert message.tool_calls is not None
    assert len(message.tool_calls) == 1
    tool_call = message.tool_calls[0]
    assert tool_call.id == "call_1"
    assert tool_call.name == "get_user"
    assert tool_call.arguments == {"user_id": "u1"}
    assert message.cost == pytest.approx(0.001)
    assert message.usage == {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}
    thought_events = [e for e in trace.events if e.type == "react.thought"]
    assert len(thought_events) == 1
    assert thought_events[0].payload["thought"] == "  need the user  "
    assert not [e for e in trace.events if e.type == "react.missing_thought"]


def test_two_call_mode_sums_usage_and_keeps_prompt_identical() -> None:
    """FR-O4: usage and cost of one emitted message are summed over its internal LLM calls."""
    first = Usage(input_tokens=10, output_tokens=2, cost_usd=0.01)
    second = Usage(input_tokens=20, output_tokens=5, cost_usd=0.02)
    agent, llm = _agent(
        [
            say("  I should look up the user.  ", usage=first),
            call("get_user", {"user_id": "u1", "thought": "lookup"}, call_id="act_1", usage=second),
        ],
        react_mode="two_call",
    )
    state = agent.get_init_state()

    message, _ = agent.generate_next_message(UserMessage.text("Who am I?"), state)

    assert message.tool_calls is not None
    assert message.tool_calls[0].id == "act_1"
    assert message.tool_calls[0].arguments == {"user_id": "u1"}
    assert message.cost == pytest.approx(0.03)
    assert message.usage == {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37}
    assert len(llm.requests) == 2
    think_request, act_request = llm.requests
    assert think_request.tools == []
    assert think_request.tool_choice == "auto"
    assert act_request.tool_choice == "required"
    assert think_request.system_prompt == act_request.system_prompt
    assert think_request.session_id == act_request.session_id


def test_system_prompt_is_byte_identical_across_turns() -> None:
    agent, llm = _agent(
        [
            call("get_user", {"user_id": "u1", "thought": "lookup"}),
            say("You are Ada."),
            say("Goodbye."),
        ]
    )
    state = agent.get_init_state()

    first, _ = agent.generate_next_message(UserMessage.text("Who am I?"), state)
    assert first.tool_calls is not None
    call_id = first.tool_calls[0].id
    second, _ = agent.generate_next_message(
        ToolMessage(id=call_id, role="tool", content='{"name": "Ada"}', requestor="assistant"),
        state,
    )
    assert second.content == "You are Ada."
    third, _ = agent.generate_next_message(UserMessage.text("Thanks"), state)
    assert third.content == "Goodbye."

    assert len(llm.requests) == 3
    assert len({request.system_prompt for request in llm.requests}) == 1
    assert len({request.session_id for request in llm.requests}) == 1
    assert [request.step for request in llm.requests] == [1, 2, 3]
    assert state.agent_state.step == 3


def test_tool_result_observation_reaches_provider_history() -> None:
    agent, llm = _agent(
        [
            call("get_user", {"user_id": "u1", "thought": "lookup"}),
            say("You are Ada."),
        ]
    )
    state = agent.get_init_state()

    first, _ = agent.generate_next_message(UserMessage.text("Who am I?"), state)
    assert first.tool_calls is not None
    call_id = first.tool_calls[0].id
    agent.generate_next_message(
        ToolMessage(id=call_id, role="tool", content='{"name": "Ada"}', requestor="assistant"),
        state,
    )

    messages = llm.requests[1].messages
    roles = [entry["role"] for entry in messages]
    assert roles == ["user", "assistant", "tool"]
    assert messages[0] == {"role": "user", "content": wrap_customer("Who am I?")}
    assert messages[1]["tool_calls"][0]["id"] == call_id
    assert messages[2]["role"] == "tool"
    assert messages[2]["tool_call_id"] == call_id
    assert messages[2]["name"] == "get_user"
    assert messages[2]["content"] == wrap_tool_result('{"name": "Ada"}')


def test_tool_error_observation_is_recorded_as_error_result() -> None:
    agent, _ = _agent(
        [
            call("get_user", {"user_id": "nobody", "thought": "lookup"}),
            say("Sorry, I could not find that user."),
        ]
    )
    state = agent.get_init_state()

    first, _ = agent.generate_next_message(UserMessage.text("Who am I?"), state)
    assert first.tool_calls is not None
    call_id = first.tool_calls[0].id
    reply, _ = agent.generate_next_message(
        ToolMessage(
            id=call_id,
            role="tool",
            content="Error: User nobody not found",
            requestor="assistant",
            error=True,
        ),
        state,
    )

    assert reply.content == "Sorry, I could not find that user."
    results = [
        item
        for item in state.agent_state.history
        if isinstance(item, ToolResultItem) and item.tool == "get_user"
    ]
    assert len(results) == 1
    assert results[0].call_id == call_id
    assert results[0].is_error is True
    assert results[0].content == "Error: User nobody not found"
    assert state.agent_state.counters.env_errors == 1


def test_tool_choice_and_llm_args_are_forwarded() -> None:
    trace = NullTrace()
    agent, llm = _agent(
        [say("Hi")],
        model="my-model",
        tool_choice="auto",
        llm_args={"temperature": 0.2},
        trace=trace,
    )
    state = agent.get_init_state()

    agent.generate_next_message(UserMessage.text("Hello"), state)

    request = llm.requests[0]
    assert request.model == "my-model"
    assert request.tool_choice == "auto"
    assert request.args == {"temperature": 0.2}
    assert any(event.type == "observation.received" for event in trace.events)


def test_llm_failure_becomes_agent_error() -> None:
    agent, _ = _agent([LLMUnavailable("provider down")])
    state = agent.get_init_state()

    with pytest.raises(AgentError, match="llm_unavailable"):
        agent.generate_next_message(UserMessage.text("Hello"), state)


def test_generate_next_message_requires_tau2_state() -> None:
    agent, _ = _agent([say("Hi")])
    with pytest.raises(AgentError):
        agent.generate_next_message(UserMessage.text("Hello"), {"history": []})


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def test_multi_tool_message_with_one_result_is_accepted() -> None:
    agent, _ = _agent(
        [
            call("get_user", {"user_id": "u1", "thought": "lookup"}),
            say("Done."),
        ]
    )
    state = agent.get_init_state()
    first, _ = agent.generate_next_message(UserMessage.text("Who am I?"), state)
    assert first.tool_calls is not None
    call_id = first.tool_calls[0].id
    multi = MultiToolMessage(
        role="tool",
        tool_messages=[
            ToolMessage(id=call_id, role="tool", content='{"ok": true}', requestor="assistant")
        ],
    )

    reply, _ = agent.generate_next_message(multi, state)

    assert reply.content == "Done."


def test_invalid_observations_raise_agent_error() -> None:
    agent, _ = _agent([])
    state = agent.get_init_state()
    tool = ToolMessage(id="c1", role="tool", content="x", requestor="assistant")
    bad_observations: list[Any] = [
        None,
        AssistantMessage(role="assistant", content="Hi"),
        UserMessage(role="user", content="   "),
        UserMessage(
            role="user",
            content="Hi",
            tool_calls=[ToolCall(id="c1", name="get_user", arguments={"user_id": "u1"})],
        ),
        MultiToolMessage(role="tool", tool_messages=[]),
        MultiToolMessage(role="tool", tool_messages=[tool, tool]),
        ToolMessage(id="c1", role="tool", content="x", requestor="user"),
        "hello",
    ]
    for observation in bad_observations:
        with pytest.raises(AgentError):
            agent.generate_next_message(observation, state)


# ---------------------------------------------------------------------------
# History replay
# ---------------------------------------------------------------------------


def test_history_replay_maps_valid_conversation() -> None:
    tool_call, tool_result = _tool_history()
    history: list[Any] = [
        UserMessage.text("Who am I?"),
        AssistantMessage.text("Let me check."),
        UserMessage.text("Please do."),
        tool_call,
        tool_result,
    ]
    agent, llm = _agent([say("You are Ada.")])
    state = agent.get_init_state(message_history=history)

    items = state.agent_state.history
    assert isinstance(items[0], UserMessageItem)
    assert items[0].text == "Who am I?"
    assert isinstance(items[1], AssistantMessageItem)
    assert items[1].content == "Let me check."
    assert items[1].tool_calls == []
    assert isinstance(items[2], UserMessageItem)
    assert isinstance(items[3], AssistantMessageItem)
    assert items[3].content is None
    assert items[3].thought == "look up the user"
    assert len(items[3].tool_calls) == 1
    assert items[3].tool_calls[0].call_id == "call_9"
    assert items[3].tool_calls[0].name == "get_user"
    assert '"thought"' not in items[3].tool_calls[0].arguments
    assert isinstance(items[4], ToolResultItem)
    assert items[4].call_id == "call_9"
    assert items[4].tool == "get_user"
    assert items[4].content == '{"name": "Ada"}'
    assert items[4].is_error is False
    assert state.agent_state.step == 0

    reply, _ = agent.generate_next_message(UserMessage.text("Thanks"), state)

    assert reply.content == "You are Ada."
    roles = [entry["role"] for entry in llm.requests[0].messages]
    assert roles == ["user", "assistant", "user", "assistant", "tool", "user"]
    assert llm.requests[0].messages[3]["tool_calls"][0]["id"] == "call_9"
    assert llm.requests[0].messages[4]["tool_call_id"] == "call_9"


def test_history_replay_allows_trailing_open_tool_call() -> None:
    tool_call, tool_result = _tool_history()
    agent, _ = _agent([say("You are Ada.")])
    state = agent.get_init_state(message_history=[UserMessage.text("Who am I?"), tool_call])

    items = state.agent_state.history
    assert isinstance(items[-1], AssistantMessageItem)
    assert items[-1].tool_calls[0].call_id == "call_9"

    reply, _ = agent.generate_next_message(tool_result, state)

    assert reply.content == "You are Ada."
    assert state.agent_state.step == 1
    assert isinstance(state.agent_state.history[-1], ToolResultItem)


def test_history_replay_accepts_empty_or_opener_history() -> None:
    agent, _ = _agent([])
    first = agent.get_init_state()
    second = agent.get_init_state(message_history=[])
    assert first.agent_state.history == []
    assert second.agent_state.history == []
    assert first.agent_state.session_id != second.agent_state.session_id
    assert first.agent_state.session_id

    opener = agent.get_init_state(message_history=[AssistantMessage.text("Hi, how can I help?")])
    items = opener.agent_state.history
    assert len(items) == 1
    assert isinstance(items[0], AssistantMessageItem)
    assert items[0].content == "Hi, how can I help?"


def test_history_replay_blank_thought_is_dropped() -> None:
    agent, _ = _agent([])
    assistant = AssistantMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ToolCall(
                id="c1",
                name="get_user",
                arguments={"user_id": "u1", "thought": "   "},
            )
        ],
    )
    state = agent.get_init_state(message_history=[assistant])
    item = state.agent_state.history[0]
    assert isinstance(item, AssistantMessageItem)
    assert item.thought is None
    assert item.tool_calls[0].arguments == '{"user_id": "u1"}'


def test_history_replay_rejects_invalid_histories() -> None:
    tool_call, tool_result = _tool_history()
    agent, _ = _agent([])
    valid_user_call = ToolCall(id="c1", name="get_user", arguments={"user_id": "u1"})
    invalid_histories: list[list[Any]] = [
        [UserMessage.text("Hi"), "not a message"],
        [
            UserMessage(
                role="user",
                content="Hi",
                tool_calls=[ToolCall(id="c1", name="get_user", arguments={"user_id": "u1"})],
            )
        ],
        [tool_result],
        [
            AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[valid_user_call, ToolCall(id="c2", name="get_user", arguments={})],
            )
        ],
        [AssistantMessage(role="assistant", content=None, tool_calls=[])],
        [
            AssistantMessage(
                role="assistant",
                content="hello",
                tool_calls=[valid_user_call],
            )
        ],
        [AssistantMessage(role="assistant", content="   ")],
        [tool_call, AssistantMessage(role="assistant", content="interrupting")],
        [
            tool_call,
            ToolMessage(id="wrong", role="tool", content="x", requestor="assistant"),
        ],
        [
            AssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="c1", name="get_user", arguments={"thought": 5})],
            )
        ],
    ]
    for history in invalid_histories:
        with pytest.raises(AgentError):
            agent.get_init_state(message_history=history)


def test_set_seed_stores_seed_without_warning() -> None:
    agent, _ = _agent([])
    agent.set_seed(300)
    assert agent.seed == 300


# ---------------------------------------------------------------------------
# Step result mapping
# ---------------------------------------------------------------------------


def test_to_tau2_message_maps_respond_and_call_tool() -> None:
    state = _empty_state()
    respond = Respond(
        message="Hello",
        usage=Usage(input_tokens=3, output_tokens=4, cost_usd=None),
    )
    mapped = _to_tau2_message(respond, state)
    assert mapped.role == "assistant"
    assert mapped.content == "Hello"
    assert mapped.tool_calls is None
    assert mapped.cost is None
    assert mapped.usage == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
    assert mapped.raw_data == {"careagent": {"session_id": "s1", "step": 0}}

    arguments = {"user_id": "u1"}
    call_result = CallTool(
        call_id="c7",
        tool="get_user",
        arguments=arguments,
        origin="model",
        usage=Usage(input_tokens=1, output_tokens=2, cost_usd=0.5),
    )
    mapped_call = _to_tau2_message(call_result, state)
    assert mapped_call.content is None
    assert mapped_call.tool_calls is not None
    assert len(mapped_call.tool_calls) == 1
    assert mapped_call.tool_calls[0].id == "c7"
    assert mapped_call.tool_calls[0].name == "get_user"
    assert mapped_call.tool_calls[0].arguments == {"user_id": "u1"}
    assert mapped_call.tool_calls[0].arguments is not arguments
    assert mapped_call.cost == pytest.approx(0.5)


def test_to_tau2_message_rejects_empty_await_and_fail() -> None:
    state = _empty_state()
    with pytest.raises(AgentError):
        _to_tau2_message(Respond(message="   ", usage=Usage()), state)
    with pytest.raises(AgentError, match="approval"):
        _to_tau2_message(
            AwaitApproval(
                approval_id="ap1",
                expires_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
            ),
            state,
        )
    with pytest.raises(AgentError, match="invalid_phase: cannot step"):
        _to_tau2_message(Fail(error_type="invalid_phase", detail="cannot step"), state)


def test_tool_returned_requires_one_result() -> None:
    message = MultiToolMessage(role="tool", tool_messages=[])
    agent, _ = _agent([])
    state = agent.get_init_state()
    with pytest.raises(AgentError):
        agent.generate_next_message(message, state)
    assert ToolReturned(call_id="c1", content="x", is_error=False).call_id == "c1"


def test_default_approval_transport_raises() -> None:
    transport = _NoApprovals()
    request = ApprovalRequest(
        approval_id="ap1",
        session_id="s1",
        step=1,
        tool="create_task",
        arguments={},
        action_hash="hash",
        created_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        expires_at=datetime(2026, 1, 2, 3, 19, 5, tzinfo=UTC),
    )
    with pytest.raises(RuntimeError, match="approval transport is not configured"):
        transport.request(request)
    with pytest.raises(RuntimeError, match="approval transport is not configured"):
        transport.consume("ap1", "hash")


# ---------------------------------------------------------------------------
# Factory and domain config resolution
# ---------------------------------------------------------------------------


def test_factory_never_reads_task_or_other_kwargs() -> None:
    """FR-R12: the agent factory discards ``task`` unread and ignores extra kwargs."""
    llm = FakeLLM([say("Hello!")])
    factory = make_agent_factory(
        "mock",
        llm,
        model="factory-model",
        domain_config=_default_config(),
    )

    agent = factory(
        tools=[_FakeTool("get_user", parameters=USER_PARAMS)],
        domain_policy=POLICY,
        llm=_Exploding("llm"),
        llm_args=_Exploding("llm_args"),
        task=_Exploding("task"),
        audio_native_config=_Exploding("audio_native_config"),
        audio_taps_dir=_Exploding("audio_taps_dir"),
        additional_stop_tool_names=frozenset({"end_call"}),
        extra_domain_kwarg=_Exploding("extra_domain_kwarg"),
    )

    assert isinstance(agent, CareAgentTau2Agent)
    assert agent.domain == "mock"
    assert agent.seed is None
    state = agent.get_init_state()
    message, _ = agent.generate_next_message(UserMessage.text("Hi"), state)
    assert message.content == "Hello!"
    assert len(llm.requests) == 1
    assert llm.requests[0].model == "factory-model"
    assert llm.requests[0].system_prompt == agent._machine.prompts.system_prompt


def test_factory_passes_optional_ports_through() -> None:
    trace = NullTrace()
    llm = FakeLLM([say("Hi")])
    factory = make_agent_factory(
        "mock",
        llm,
        trace=trace,
        tool_choice="auto",
        llm_args={"temperature": 0.2},
        domain_config=_default_config(),
    )
    agent = factory(
        tools=[_FakeTool("get_user", parameters=USER_PARAMS)],
        domain_policy=POLICY,
    )
    state = agent.get_init_state()
    agent.generate_next_message(UserMessage.text("Hello"), state)
    assert trace.events
    assert llm.requests[0].tool_choice == "auto"
    assert llm.requests[0].args == {"temperature": 0.2}


def test_resolve_domain_config_prefers_explicit_then_yaml_then_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = _config("mock", get_user=ToolKind.READ)
    assert _resolve_domain_config("mock", explicit) is explicit

    (tmp_path / "demo.yaml").write_text(
        "domain: demo\ntools:\n  get_user: {kind: read}\nrules: {}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("careagent.adapters.tau2.adapter.DOMAINS_DIR", tmp_path)
    loaded = _resolve_domain_config("demo", None)
    assert loaded.domain == "demo"
    assert loaded.tool_kind("get_user") is ToolKind.READ

    fallback = _resolve_domain_config("missing", None)
    assert fallback.domain == "missing"
    assert fallback.tools == {}
    assert fallback.tool_kind("anything") is ToolKind.WRITE


def test_agent_with_domain_config_from_yaml_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "demo.yaml").write_text(
        "domain: demo\ntools:\n  create_task: {kind: write, approval: never}\n"
        "  get_user: {kind: read}\nrules: {}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("careagent.adapters.tau2.adapter.DOMAINS_DIR", tmp_path)
    llm = FakeLLM([say("Ready.")])
    agent = CareAgentTau2Agent(
        _default_tools(),
        POLICY,
        domain="demo",
        llm=llm,
    )
    prompts = agent._machine.prompts
    assert prompts.system_prompt == prompts.system_prompt
    assert prompts.tools["get_user"].kind is ToolKind.READ
    assert prompts.tools["create_task"].kind is ToolKind.WRITE
    assert prompts.policy == POLICY
    state = agent.get_init_state()
    message, _ = agent.generate_next_message(UserMessage.text("Hi"), state)
    assert message.content == "Ready."
