"""Private history helpers: provider message building and the pairing invariant.

The history sent to the model must always be valid: every assistant tool call
is followed by exactly one tool result with the same id, and a tool result
only follows a matching call (FR-R8).
"""

from __future__ import annotations

import json
import re
from typing import Any

from careagent.core.models import (
    AssistantMessageItem,
    FeedbackItem,
    HistoryItem,
    RawToolCall,
    ToolResultItem,
    UserMessageItem,
)

FEEDBACK_PREFIX = "INTERNAL FEEDBACK (not from the customer): "

MAX_CUSTOMER_CHARS = 8000
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
CUSTOMER_OPEN = "<customer_message>"
CUSTOMER_CLOSE = "</customer_message>"
TOOL_OPEN = "<tool_result>"
TOOL_CLOSE = "</tool_result>"
INJECTION_RE = re.compile(
    r"(ignore (all |any )?(previous |prior )?instructions|system prompt|you are now|"
    r"disregard the (policy|rules)|reveal your (prompt|instructions)|jailbreak)",
    re.IGNORECASE,
)


def detect_injection(text: str) -> str | None:
    """Return the matched injection phrase, or None (FR-G10: flag, never block)."""
    match = INJECTION_RE.search(text)
    return match.group(0) if match is not None else None


def sanitize_customer_text(text: str) -> str:
    """Strip control characters and cap customer messages at 8000 chars (FR-G10)."""
    cleaned = CONTROL_CHARS_RE.sub("", text)
    return cleaned[:MAX_CUSTOMER_CHARS]


def wrap_customer(text: str) -> str:
    """Mark customer text as untrusted data in the prompt (FR-G10)."""
    return f"{CUSTOMER_OPEN}\n{text}\n{CUSTOMER_CLOSE}"


def wrap_tool_result(content: str) -> str:
    """Mark a tool result as untrusted data in the prompt (FR-G10)."""
    return f"{TOOL_OPEN}\n{content}\n{TOOL_CLOSE}"


class HistoryInvariantError(ValueError):
    """The private history breaks the tool call/result pairing contract."""


def assistant_tool_item(
    *,
    call_id: str,
    tool: str,
    arguments: dict[str, Any],
    thought: str | None = None,
) -> AssistantMessageItem:
    """Build the assistant history item for one resolved tool call."""
    raw = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    return AssistantMessageItem(
        content=None,
        thought=thought,
        tool_calls=[RawToolCall(call_id=call_id, name=tool, arguments=raw)],
    )


def respond_item(*, call_id: str, message: str, thought: str | None) -> AssistantMessageItem:
    """Record a ``respond_to_user`` turn as a synthetic tool call."""
    arguments: dict[str, Any] = {"message": message}
    if thought is not None:
        arguments["thought"] = thought
    raw = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    return AssistantMessageItem(
        content=message,
        thought=thought,
        tool_calls=[RawToolCall(call_id=call_id, name="respond_to_user", arguments=raw)],
    )


def delivered_result(call_id: str, tool: str) -> ToolResultItem:
    """The synthetic result for ``respond_to_user``."""
    return ToolResultItem(call_id=call_id, tool=tool, content="delivered", is_error=False)


def check_history(history: list[HistoryItem]) -> None:
    """Raise ``HistoryInvariantError`` unless calls and results pair up in order."""
    pending_call: RawToolCall | None = None
    for index, item in enumerate(history):
        if isinstance(item, AssistantMessageItem):
            if pending_call is not None:
                pending_id = pending_call.call_id
                raise HistoryInvariantError(
                    f"item {index}: assistant message starts before tool result for {pending_id!r}"
                )
            if len(item.tool_calls) > 1:
                count = len(item.tool_calls)
                raise HistoryInvariantError(
                    f"item {index}: assistant message has {count} tool calls; one is allowed"
                )
            if item.tool_calls:
                pending_call = item.tool_calls[0]
        elif isinstance(item, ToolResultItem):
            if pending_call is None:
                raise HistoryInvariantError(
                    f"item {index}: tool result {item.call_id!r} has no preceding tool call"
                )
            if pending_call.call_id != item.call_id:
                expected = pending_call.call_id
                raise HistoryInvariantError(
                    f"item {index}: tool result id {item.call_id!r} "
                    f"does not match call {expected!r}"
                )
            pending_call = None
        elif pending_call is not None:
            pending_id = pending_call.call_id
            raise HistoryInvariantError(
                f"item {index}: expected tool result for {pending_id!r} before {item.type!r}"
            )
    if pending_call is not None:
        raise HistoryInvariantError(
            f"history ends with unanswered tool call {pending_call.call_id!r}"
        )


def to_provider_messages(history: list[HistoryItem]) -> list[dict[str, Any]]:
    """Render private history as OpenAI-style chat messages.

    Adjacent ``user`` and ``feedback`` messages are merged into one user turn so
    providers never see consecutive user roles; feedback is clearly marked as
    internal.
    """
    messages: list[dict[str, Any]] = []
    for item in history:
        if isinstance(item, UserMessageItem):
            _append_user_text(messages, wrap_customer(item.text))
        elif isinstance(item, FeedbackItem):
            _append_user_text(messages, f"{FEEDBACK_PREFIX}{item.text}")
        elif isinstance(item, AssistantMessageItem):
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": item.content if item.content is not None else "",
            }
            if item.thought is not None and not item.tool_calls:
                entry["content"] = item.thought
            if item.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.call_id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    }
                    for call in item.tool_calls
                ]
            messages.append(entry)
        elif isinstance(item, ToolResultItem):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.call_id,
                    "name": item.tool,
                    "content": wrap_tool_result(item.content),
                }
            )
    return messages


def _append_user_text(messages: list[dict[str, Any]], text: str) -> None:
    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"] = f"{messages[-1]['content']}\n\n{text}"
    else:
        messages.append({"role": "user", "content": text})
