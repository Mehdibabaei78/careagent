"""Deterministic scripted model for offline tests (NFR-2).

``FakeLLM`` plays a fixed list of replies, records every request and fails
loudly on an unexpected extra call so tests never silently pass on a wrong
script.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from careagent.core.models import LLMReply, LLMRequest, RawToolCall, Usage

ReplyFactory = Callable[[LLMRequest], "FakeReply"]
FakeReply = LLMReply | Exception | dict[str, Any] | ReplyFactory


def say(
    content: str,
    *,
    usage: Usage | None = None,
    finish_reason: str = "stop",
) -> LLMReply:
    """Build a plain-text reply with no tool calls."""
    return LLMReply(
        content=content,
        tool_calls=[],
        usage=usage if usage is not None else Usage(),
        finish_reason=finish_reason,
    )


def call(
    name: str,
    arguments: dict[str, Any],
    *,
    call_id: str = "call_1",
    usage: Usage | None = None,
    extra: Sequence[RawToolCall] = (),
    content: str | None = None,
) -> LLMReply:
    """Build a reply containing one tool call (plus optional extra calls)."""
    calls = [
        RawToolCall(
            call_id=call_id,
            name=name,
            arguments=json.dumps(arguments, sort_keys=True),
        ),
        *extra,
    ]
    return LLMReply(
        content=content,
        tool_calls=calls,
        usage=usage if usage is not None else Usage(),
        finish_reason="tool_calls",
    )


def error_reply(exc: Exception) -> Exception:
    """Mark an exception as the scripted outcome of one call."""
    return exc


class FakeLLM:
    """Plays scripted replies in order and records the requests it receives."""

    def __init__(self, replies: Sequence[FakeReply] = (), *, name: str = "fake") -> None:
        self._replies: list[FakeReply] = list(replies)
        self._index = 0
        self.name = name
        self.requests: list[LLMRequest] = []

    @property
    def remaining(self) -> int:
        """Number of scripted replies not yet consumed."""
        return len(self._replies) - self._index

    def complete(self, request: LLMRequest) -> LLMReply:
        self.requests.append(request)
        if self._index >= len(self._replies):
            raise AssertionError(
                f"FakeLLM {self.name!r} received an unexpected extra call "
                f"#{len(self.requests)} after {len(self._replies)} scripted replies"
            )
        item = self._replies[self._index]
        self._index += 1
        if isinstance(item, Exception):
            raise item
        if isinstance(item, LLMReply):
            return item
        if isinstance(item, dict):
            return LLMReply.model_validate(item)
        result = item(request)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, LLMReply):
            return result
        if isinstance(result, dict):
            return LLMReply.model_validate(result)
        raise AssertionError("reply factories must return an LLMReply, dict or exception")


__all__ = ["FakeLLM", "FakeReply", "call", "error_reply", "say"]
