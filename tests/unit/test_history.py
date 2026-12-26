"""Unit tests for the private history helpers in ``careagent.core.history``."""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from careagent.core.history import (
    FEEDBACK_PREFIX,
    HistoryInvariantError,
    assistant_tool_item,
    check_history,
    delivered_result,
    respond_item,
    to_provider_messages,
    wrap_customer,
    wrap_tool_result,
)
from careagent.core.models import (
    AssistantMessageItem,
    FeedbackItem,
    HistoryItem,
    RawToolCall,
    ToolResultItem,
    UserMessageItem,
)


def _call(call_id: str = "call_1", tool: str = "get_user") -> RawToolCall:
    return RawToolCall(call_id=call_id, name=tool, arguments="{}")


def _assistant_call(call_id: str = "call_1", tool: str = "get_user") -> AssistantMessageItem:
    return AssistantMessageItem(tool_calls=[_call(call_id, tool)])


def _result(call_id: str = "call_1", tool: str = "get_user") -> ToolResultItem:
    return ToolResultItem(call_id=call_id, tool=tool, content="ok")


def _unit_step() -> st.SearchStrategy[list[HistoryItem]]:
    call_id = st.text(alphabet="abcdef", min_size=1, max_size=4)
    tool = st.sampled_from(["get_user", "update_user"])
    respond = st.builds(
        lambda call_id, message: [
            AssistantMessageItem(tool_calls=[RawToolCall(call_id=call_id, name="respond_to_user")]),
            ToolResultItem(call_id=call_id, tool="respond_to_user", content="delivered"),
        ],
        call_id=call_id,
        message=st.text(max_size=10),
    )
    tool_pair = st.builds(
        lambda call_id, name, content: [
            AssistantMessageItem(tool_calls=[RawToolCall(call_id=call_id, name=name)]),
            ToolResultItem(call_id=call_id, tool=name, content=content),
        ],
        call_id=call_id,
        name=tool,
        content=st.text(max_size=10),
    )
    plain_assistant = st.builds(
        lambda content, thought: [
            AssistantMessageItem(content=content, thought=thought, tool_calls=[])
        ],
        content=st.one_of(st.none(), st.text(max_size=10)),
        thought=st.one_of(st.none(), st.text(max_size=10)),
    )
    user = st.builds(lambda text: [UserMessageItem(text=text)], st.text(max_size=10))
    feedback = st.builds(lambda text: [FeedbackItem(text=text)], st.text(max_size=10))
    return st.one_of(respond, tool_pair, plain_assistant, user, feedback)


@settings(max_examples=80, deadline=None)
@given(steps=st.lists(_unit_step(), max_size=8))
def test_random_valid_sequences_keep_history_invariant_and_provider_shape(
    steps: list[list[HistoryItem]],
) -> None:
    """FR-R8: any valid sequence of steps gives a valid history and provider messages."""
    history: list[HistoryItem] = [item for step in steps for item in step]
    check_history(history)
    messages = to_provider_messages(history)
    for index, message in enumerate(messages):
        if message["role"] == "assistant" and message.get("tool_calls"):
            call = message["tool_calls"][0]
            assert index + 1 < len(messages)
            following = messages[index + 1]
            assert following["role"] == "tool"
            assert following["tool_call_id"] == call["id"]
        if message["role"] == "user" and index > 0:
            assert messages[index - 1]["role"] != "user"
    for message in messages:
        assert message["role"] in {"user", "assistant", "tool"}


def test_check_history_allows_assistant_without_tool_calls() -> None:
    """FR-R8: assistant-only and user-only histories are valid."""
    check_history([])
    check_history(
        [
            UserMessageItem(text="hi"),
            AssistantMessageItem(content="hello", thought="greet"),
            FeedbackItem(text="note"),
        ]
    )


def test_check_history_rejects_assistant_before_tool_result() -> None:
    """FR-R8: a second assistant message before the pending tool result is rejected."""
    with pytest.raises(HistoryInvariantError) as excinfo:
        check_history([_assistant_call(), AssistantMessageItem(content="oops")])
    assert str(excinfo.value) == "item 1: assistant message starts before tool result for 'call_1'"


def test_check_history_rejects_multiple_tool_calls() -> None:
    """FR-R8: an assistant message may carry at most one tool call."""
    with pytest.raises(HistoryInvariantError) as excinfo:
        check_history([AssistantMessageItem(tool_calls=[_call("c1"), _call("c2")])])
    assert str(excinfo.value) == "item 0: assistant message has 2 tool calls; one is allowed"


def test_check_history_rejects_orphan_tool_result() -> None:
    """FR-R8: a tool result with no preceding tool call is rejected."""
    with pytest.raises(HistoryInvariantError) as excinfo:
        check_history([_result("call_9")])
    assert str(excinfo.value) == "item 0: tool result 'call_9' has no preceding tool call"


def test_check_history_rejects_mismatched_result_id() -> None:
    """FR-R8: a tool result whose id differs from the pending call is rejected."""
    with pytest.raises(HistoryInvariantError) as excinfo:
        check_history([_assistant_call("call_1"), _result("call_2")])
    assert str(excinfo.value) == "item 1: tool result id 'call_2' does not match call 'call_1'"


def test_check_history_rejects_other_item_before_tool_result() -> None:
    """FR-R8: only the matching tool result may follow an assistant tool call."""
    with pytest.raises(HistoryInvariantError) as excinfo:
        check_history([_assistant_call("call_1"), UserMessageItem(text="wait")])
    assert str(excinfo.value) == "item 1: expected tool result for 'call_1' before 'user'"
    with pytest.raises(HistoryInvariantError) as excinfo:
        check_history([_assistant_call("call_1"), FeedbackItem(text="note")])
    assert str(excinfo.value) == "item 1: expected tool result for 'call_1' before 'feedback'"


def test_check_history_rejects_unanswered_tail() -> None:
    """FR-R8: history may not end with an unanswered tool call."""
    with pytest.raises(HistoryInvariantError) as excinfo:
        check_history([_assistant_call("call_1")])
    assert str(excinfo.value) == "history ends with unanswered tool call 'call_1'"


def test_to_provider_messages_merges_user_and_feedback() -> None:
    """FR-R8: adjacent user and feedback items merge into one user turn."""
    history: list[HistoryItem] = [
        UserMessageItem(text="first"),
        FeedbackItem(text="internal note"),
        UserMessageItem(text="second"),
        FeedbackItem(text="another note"),
    ]
    messages = to_provider_messages(history)
    assert messages == [
        {
            "role": "user",
            "content": (
                f"{wrap_customer('first')}\n\n"
                f"{FEEDBACK_PREFIX}internal note\n\n"
                f"{wrap_customer('second')}\n\n"
                f"{FEEDBACK_PREFIX}another note"
            ),
        }
    ]


def test_to_provider_messages_renders_assistant_and_tool_messages() -> None:
    """FR-R8: assistant tool calls and tool results map to OpenAI chat messages."""
    history: list[HistoryItem] = [
        UserMessageItem(text="look up u1"),
        AssistantMessageItem(content=None, thought="private", tool_calls=[_call("call_1")]),
        ToolResultItem(call_id="call_1", tool="get_user", content="raw content", is_error=True),
        AssistantMessageItem(content="plain", thought="thinking", tool_calls=[]),
        AssistantMessageItem(content=None, thought="only thought", tool_calls=[]),
        AssistantMessageItem(content=None, thought=None, tool_calls=[]),
    ]
    messages = to_provider_messages(history)
    assert messages[1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_user", "arguments": "{}"},
            }
        ],
    }
    assert messages[2] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "get_user",
        "content": wrap_tool_result("raw content"),
    }
    assert "is_error" not in messages[2]
    assert messages[3] == {"role": "assistant", "content": "thinking"}
    assert messages[4] == {"role": "assistant", "content": "only thought"}
    assert messages[5] == {"role": "assistant", "content": ""}


def test_assistant_tool_item_builds_private_call() -> None:
    """FR-R8: assistant_tool_item serializes arguments with sorted keys and raw unicode."""
    item = assistant_tool_item(
        call_id="call_1",
        tool="update_user",
        arguments={"b": 2, "a": "café"},
        thought="why",
    )
    assert item.type == "assistant"
    assert item.content is None
    assert item.thought == "why"
    assert len(item.tool_calls) == 1
    call = item.tool_calls[0]
    assert call.call_id == "call_1"
    assert call.name == "update_user"
    assert call.arguments == '{"a": "café", "b": 2}'
    assert json.loads(call.arguments) == {"a": "café", "b": 2}


def test_respond_item_builds_synthetic_tool_call() -> None:
    """FR-R8: respond_item records the message and optional thought as arguments."""
    without = respond_item(call_id="call_1", message="hello", thought=None)
    assert without.content == "hello"
    assert without.thought is None
    call = without.tool_calls[0]
    assert call.name == "respond_to_user"
    assert call.arguments == '{"message": "hello"}'

    with_thought = respond_item(call_id="call_2", message="héllo", thought="say hi")
    assert with_thought.content == "héllo"
    assert with_thought.thought == "say hi"
    assert with_thought.tool_calls[0].arguments == '{"message": "héllo", "thought": "say hi"}'
    assert json.loads(with_thought.tool_calls[0].arguments) == {
        "message": "héllo",
        "thought": "say hi",
    }


def test_delivered_result_is_synthetic_success() -> None:
    """FR-R8: respond_to_user gets a synthetic successful result 'delivered'."""
    result = delivered_result("call_1", "respond_to_user")
    assert result.type == "tool_result"
    assert result.call_id == "call_1"
    assert result.tool == "respond_to_user"
    assert result.content == "delivered"
    assert result.is_error is False
