"""Unit tests for the scripted offline model in ``careagent.adapters.llm_fake``."""

from __future__ import annotations

import json

import pytest

from careagent.adapters.llm_fake import FakeLLM, call, error_reply, say
from careagent.core.models import LLMReply, LLMRequest, RawToolCall, Usage


def _request(step: int = 1) -> LLMRequest:
    return LLMRequest(
        model="test-model",
        system_prompt="system",
        messages=[{"role": "user", "content": "hello"}],
        tools=[],
        session_id="s1",
        step=step,
    )


def test_say_builds_plain_text_reply_with_defaults() -> None:
    """NFR-2: say builds a reply with text, no tool calls and default usage."""
    reply = say("Hello there")
    assert reply == LLMReply(
        content="Hello there",
        tool_calls=[],
        usage=Usage(),
        finish_reason="stop",
        retries=0,
    )


def test_say_keeps_custom_usage_and_finish_reason() -> None:
    """NFR-2: say passes through explicit usage and finish_reason."""
    usage = Usage(input_tokens=3, output_tokens=2, cost_usd=None, latency_ms=7)
    reply = say("x", usage=usage, finish_reason="length")
    assert reply.content == "x"
    assert reply.usage == usage
    assert reply.finish_reason == "length"


def test_call_builds_one_tool_call_with_sorted_json_arguments() -> None:
    """NFR-2: call serializes arguments with sorted keys and marks the reply as tool_calls."""
    reply = call("get_user", {"user_id": "u1", "thought": "Need the profile"})
    assert reply.finish_reason == "tool_calls"
    assert reply.content is None
    assert len(reply.tool_calls) == 1
    raw = reply.tool_calls[0]
    assert raw.call_id == "call_1"
    assert raw.name == "get_user"
    assert raw.arguments == '{"thought": "Need the profile", "user_id": "u1"}'
    assert json.loads(raw.arguments) == {"thought": "Need the profile", "user_id": "u1"}
    assert reply.usage == Usage()


def test_call_supports_extra_calls_content_and_usage() -> None:
    """NFR-2: call appends extra raw calls after the first and keeps explicit options."""
    usage = Usage(input_tokens=10, output_tokens=4, cost_usd=0.01, latency_ms=25)
    extra = [
        RawToolCall(call_id="call_2", name="update_user", arguments="{}"),
        RawToolCall(call_id="call_3", name="other", arguments="[]"),
    ]
    reply = call(
        "get_user",
        {"thought": "t", "user_id": "u1"},
        call_id="call_a",
        usage=usage,
        extra=extra,
        content="thinking out loud",
    )
    assert [c.call_id for c in reply.tool_calls] == ["call_a", "call_2", "call_3"]
    assert [c.name for c in reply.tool_calls] == ["get_user", "update_user", "other"]
    assert reply.tool_calls[1:] == extra
    assert reply.content == "thinking out loud"
    assert reply.usage == usage
    assert reply.finish_reason == "tool_calls"


def test_error_reply_returns_the_same_exception() -> None:
    """NFR-2: error_reply marks the exact exception object as a scripted outcome."""
    exc = RuntimeError("boom")
    assert error_reply(exc) is exc


def test_fake_llm_plays_scripted_replies_in_order_and_records_requests() -> None:
    """NFR-2: FakeLLM returns replies in order, decrements remaining and logs requests."""
    first = say("one")
    second = call("get_user", {"thought": "t"})
    third: dict[str, object] = {"content": "three", "tool_calls": [], "finish_reason": "stop"}
    fake = FakeLLM([first, second, third])
    assert fake.name == "fake"
    assert fake.remaining == 3
    assert fake.requests == []

    req1 = _request(step=1)
    assert fake.complete(req1) == first
    assert fake.remaining == 2
    assert fake.requests == [req1]

    req2 = _request(step=2)
    assert fake.complete(req2) == second
    assert fake.remaining == 1

    req3 = _request(step=3)
    reply3 = fake.complete(req3)
    assert reply3 == LLMReply(content="three", finish_reason="stop")
    assert fake.remaining == 0
    assert fake.requests == [req1, req2, req3]
    assert fake.requests[2] is req3


def test_fake_llm_raises_scripted_exception_and_consumes_it() -> None:
    """NFR-2: a scripted exception is raised once and the script moves on."""
    exc = TimeoutError("slow model")
    fake = FakeLLM([exc, say("recovered")], name="flaky")
    with pytest.raises(TimeoutError, match="slow model"):
        fake.complete(_request())
    assert fake.remaining == 1
    assert len(fake.requests) == 1
    assert fake.complete(_request()).content == "recovered"
    assert fake.remaining == 0


def test_fake_llm_callable_factory_receives_request_and_runs_once() -> None:
    """NFR-2: a callable reply is evaluated with the request exactly once."""
    seen: list[LLMRequest] = []

    def factory(request: LLMRequest) -> LLMReply:
        seen.append(request)
        return say(f"step {request.step}")

    fake = FakeLLM([factory], name="factory")
    request = _request(step=4)
    reply = fake.complete(request)
    assert reply.content == "step 4"
    assert seen == [request]
    assert fake.remaining == 0


def test_fake_llm_callable_returning_exception_raises_it() -> None:
    """NFR-2: a callable reply that returns an exception raises it."""
    exc = ConnectionError("offline")

    def factory(request: LLMRequest) -> Exception:
        del request
        return exc

    fake = FakeLLM([factory])
    with pytest.raises(ConnectionError, match="offline"):
        fake.complete(_request())


def test_fake_llm_extra_call_fails_loudly_with_exact_message() -> None:
    """NFR-2: an unexpected extra call raises AssertionError naming the count and name."""
    fake = FakeLLM([say("one"), say("two")], name="scripted")
    fake.complete(_request(step=1))
    fake.complete(_request(step=2))
    with pytest.raises(AssertionError) as excinfo:
        fake.complete(_request(step=3))
    assert str(excinfo.value) == (
        "FakeLLM 'scripted' received an unexpected extra call #3 after 2 scripted replies"
    )
    assert len(fake.requests) == 3
    assert fake.remaining == 0


def test_fake_llm_empty_script_fails_on_first_call() -> None:
    """NFR-2: a FakeLLM with no scripted replies fails on the very first call."""
    fake = FakeLLM()
    assert fake.remaining == 0
    with pytest.raises(AssertionError) as excinfo:
        fake.complete(_request())
    assert str(excinfo.value) == (
        "FakeLLM 'fake' received an unexpected extra call #1 after 0 scripted replies"
    )
    assert len(fake.requests) == 1
