"""Unit tests for the LiteLLM adapter (T1.6, FR-R13, mocked provider)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from careagent.adapters import llm_litellm
from careagent.adapters.llm_litellm import (
    BACKOFF_BASE_SECONDS,
    LiteLLMClient,
    backoff_delay,
    is_transient_error,
)
from careagent.config import LLMConfig
from careagent.core.errors import LLMUnavailable
from careagent.core.models import LLMRequest, Usage, canonical_json

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Read one order",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    }
]


def make_request(**overrides: Any) -> LLMRequest:
    """Build a small request with sane defaults."""
    base: dict[str, Any] = {
        "model": "test/model-a",
        "system_prompt": "You are a careful agent.",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": TOOLS,
        "tool_choice": "required",
        "args": {},
        "session_id": "s1",
        "step": 0,
    }
    base.update(overrides)
    return LLMRequest(**base)


def tool_call(
    name: str = "get_order",
    arguments: Any = '{"order_id": "o1"}',
    *,
    call_id: str | None = "call_abc",
) -> SimpleNamespace:
    """Build an OpenAI-style tool call object."""
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def provider_reply(
    *,
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    prompt_tokens: int = 11,
    completion_tokens: int = 7,
    cached_tokens: int = 3,
    finish_reason: str = "tool_calls",
    model: str = "test/model-a",
) -> SimpleNamespace:
    """Build an OpenAI-style chat completion response."""
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
    )
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage, model=model)


class FakeClock:
    """Monotonic clock a test can advance."""

    def __init__(self, start: float = 0.0) -> None:
        self.value = start

    def now(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class FakeCompletion:
    """Plays scripted responses or exceptions; records every call."""

    def __init__(
        self,
        outcomes: list[Any],
        *,
        clock: FakeClock | None = None,
        call_seconds: float = 0.0,
    ) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.clock = clock
        self.call_seconds = call_seconds

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.clock is not None:
            self.clock.advance(self.call_seconds)
        if not self.outcomes:
            raise AssertionError("unexpected extra provider call")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def make_client(
    completion: Any,
    *,
    sleeps: list[float] | None = None,
    clock: FakeClock | None = None,
    rng: float = 0.0,
    cost_fn: Any = None,
    **overrides: Any,
) -> LiteLLMClient:
    """Build a client wired to fake sleep, rng, clock and completion."""
    recorded = sleeps if sleeps is not None else []
    kwargs: dict[str, Any] = {
        "model": "test/model-a",
        "timeout_seconds": 30,
        "max_attempts": 4,
        "sleep": recorded.append,
        "rng": lambda: rng,
        "clock": clock.now if clock is not None else (lambda: 0.0),
        "completion": completion,
        "cost_fn": cost_fn if cost_fn is not None else (lambda _response: 0.25),
    }
    kwargs.update(overrides)
    return LiteLLMClient(**kwargs)


# ---------------------------------------------------------------------------
# Request building and response parsing
# ---------------------------------------------------------------------------


def test_litellm_sends_timeout_drop_params_and_disables_parallel_tool_calls() -> None:
    """The provider call carries timeout, drop_params and parallel_tool_calls=False."""
    completion = FakeCompletion([provider_reply(tool_calls=[tool_call()])])
    client = make_client(completion, args={"temperature": 0.2})
    client.complete(make_request())
    assert len(completion.calls) == 1
    sent = completion.calls[0]
    assert sent["model"] == "test/model-a"
    assert sent["messages"][0] == {"role": "system", "content": "You are a careful agent."}
    assert sent["messages"][1] == {"role": "user", "content": "hello"}
    assert sent["tools"] == TOOLS
    assert sent["tool_choice"] == "required"
    assert sent["timeout"] == 30
    assert sent["drop_params"] is True
    assert sent["parallel_tool_calls"] is False
    assert sent["num_retries"] == 0
    assert sent["temperature"] == 0.2


def test_litellm_parses_tool_calls_usage_cost_and_finish_reason() -> None:
    """Tool calls, token counts, cached tokens, cost and latency are extracted."""
    clock = FakeClock()
    reply = provider_reply(tool_calls=[tool_call()], finish_reason="tool_calls")
    completion = FakeCompletion([reply], clock=clock, call_seconds=0.4)
    client = make_client(completion, clock=clock, cost_fn=lambda _r: 0.0125)
    result = client.complete(make_request())
    assert result.content is None
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.call_id == "call_abc"
    assert call.name == "get_order"
    assert call.arguments == '{"order_id": "o1"}'
    assert result.finish_reason == "tool_calls"
    assert result.retries == 0
    assert result.usage == Usage(
        llm_calls=1,
        input_tokens=11,
        output_tokens=7,
        cached_tokens=3,
        cost_usd=0.0125,
        latency_ms=400,
    )


def test_litellm_parses_plain_text_reply_and_mapping_response() -> None:
    """Plain text replies and dict-shaped responses are both accepted."""
    response: dict[str, Any] = {
        "choices": [
            {
                "message": {
                    "content": "Sure, done.",
                    "tool_calls": [
                        {"function": {"name": "get_order", "arguments": {"order_id": "o9"}}}
                    ],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "cache_read_input_tokens": 4,
        },
    }
    client = make_client(FakeCompletion([response]))
    result = client.complete(make_request())
    assert result.content == "Sure, done."
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].call_id == "call_1"
    assert result.tool_calls[0].arguments == canonical_json({"order_id": "o9"})
    assert result.usage.input_tokens == 5
    assert result.usage.output_tokens == 2
    assert result.usage.cached_tokens == 4
    assert result.finish_reason == "stop"


def test_litellm_reports_unknown_price_as_none_not_zero() -> None:
    """FR-O3: a missing price is ``None`` and never ``0``."""
    completion = FakeCompletion([provider_reply(content="hi", finish_reason="stop")])

    def failing_cost(_response: Any) -> float | None:
        raise ValueError("model not in price map")

    client = make_client(completion, cost_fn=failing_cost)
    result = client.complete(make_request())
    assert result.usage.cost_usd is None
    assert result.usage.input_tokens == 11


def test_litellm_default_cost_and_completion_hooks_use_litellm_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without injected callables the adapter calls litellm.completion/cost."""
    seen: dict[str, Any] = {}
    response = provider_reply(content="hello", finish_reason="stop")

    def fake_completion(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return response

    def fake_cost(*, completion_response: Any) -> float:
        assert completion_response is response
        return 0.03

    monkeypatch.setattr(llm_litellm.litellm, "completion", fake_completion)
    monkeypatch.setattr(llm_litellm.litellm, "completion_cost", fake_cost)
    client = LiteLLMClient("test/model-a", timeout_seconds=12, sleep=lambda _s: None)
    result = client.complete(make_request(model=""))
    assert seen["model"] == "test/model-a"
    assert seen["timeout"] == 12
    assert result.usage.cost_usd == 0.03


def test_litellm_prefers_hidden_response_cost_when_present() -> None:
    """A response carrying ``_hidden_params.response_cost`` uses it directly."""
    response = provider_reply(content="ok", finish_reason="stop")
    response._hidden_params = {"response_cost": 0.0042}
    client = make_client(FakeCompletion([response]), cost_fn=None)
    client._cost_fn = None  # exercise the litellm cost path with hidden params
    result = client.complete(make_request())
    assert result.usage.cost_usd == 0.0042


def test_litellm_two_call_think_request_omits_tool_choice_when_no_tools() -> None:
    """A tools-less request (two_call think) sends no tool_choice."""
    completion = FakeCompletion([provider_reply(content="thinking", finish_reason="stop")])
    client = make_client(completion)
    client.complete(make_request(tools=[], tool_choice="auto"))
    sent = completion.calls[0]
    assert sent["tools"] == []
    assert "tool_choice" not in sent


def test_litellm_request_tool_choice_and_args_override_config() -> None:
    """The request's tool_choice and per-call args win over client defaults."""
    completion = FakeCompletion([provider_reply(content="hi", finish_reason="stop")])
    client = make_client(completion, args={"temperature": 0.9, "top_p": 0.5})
    client.complete(make_request(tool_choice="auto", args={"temperature": 0.1}))
    sent = completion.calls[0]
    assert sent["tool_choice"] == "auto"
    assert sent["temperature"] == 0.1
    assert sent["top_p"] == 0.5


# ---------------------------------------------------------------------------
# Retries and failures (FR-R13)
# ---------------------------------------------------------------------------


def test_litellm_retries_transient_errors_with_exponential_backoff_and_jitter() -> None:
    """FR-R13: timeouts, 429 and 5xx retry with growing backed-off delays."""
    clock = FakeClock()
    replies = [
        TimeoutError("slow"),
        _status_error("RateLimitError", 429),
        _status_error("ServiceUnavailableError", 503),
        provider_reply(content="finally", finish_reason="stop"),
    ]
    sleeps: list[float] = []
    completion = FakeCompletion(replies, clock=clock, call_seconds=0.1)
    client = make_client(completion, sleeps=sleeps, clock=clock, rng=0.0, max_attempts=4)
    result = client.complete(make_request())
    assert result.content == "finally"
    assert result.retries == 3
    assert len(completion.calls) == 4
    assert sleeps == pytest.approx(
        [BACKOFF_BASE_SECONDS * 0.5, BACKOFF_BASE_SECONDS, BACKOFF_BASE_SECONDS * 2]
    )
    assert sleeps == sorted(sleeps)
    assert result.usage.latency_ms == 400


def test_litellm_jitter_scales_delay_within_window() -> None:
    """FR-R13: jitter varies the delay between half and the full backoff window."""
    low = backoff_delay(1, lambda: 0.0, base=0.5, cap=8.0)
    high = backoff_delay(1, lambda: 1.0, base=0.5, cap=8.0)
    assert low == pytest.approx(0.25)
    assert high == pytest.approx(0.5)
    assert backoff_delay(3, lambda: 1.0, base=0.5, cap=8.0) == pytest.approx(2.0)
    assert backoff_delay(10, lambda: 1.0, base=0.5, cap=8.0) == pytest.approx(8.0)


def test_litellm_raises_unavailable_after_four_failed_attempts() -> None:
    """FR-R13: at most four attempts, then LLMUnavailable with no invented reply."""
    sleeps: list[float] = []
    completion = FakeCompletion(
        [
            TimeoutError("t1"),
            _status_error("RateLimitError", 429),
            _status_error("InternalServerError", 500),
            TimeoutError("t4"),
        ]
    )
    client = make_client(completion, sleeps=sleeps, max_attempts=4)
    with pytest.raises(LLMUnavailable) as excinfo:
        client.complete(make_request())
    assert "4 attempts" in str(excinfo.value)
    assert len(completion.calls) == 4
    assert len(sleeps) == 3


def test_litellm_respects_lower_max_attempts_setting() -> None:
    """A configured ``max_attempts`` below four stops earlier."""
    sleeps: list[float] = []
    completion = FakeCompletion([TimeoutError("a"), TimeoutError("b")])
    client = make_client(completion, sleeps=sleeps, max_attempts=2)
    with pytest.raises(LLMUnavailable):
        client.complete(make_request())
    assert len(completion.calls) == 2
    assert len(sleeps) == 1


def test_litellm_does_not_retry_permanent_errors() -> None:
    """FR-R13: permanent errors raise LLMUnavailable immediately."""
    sleeps: list[float] = []
    completion = FakeCompletion([_status_error("BadRequestError", 400)])
    client = make_client(completion, sleeps=sleeps)
    with pytest.raises(LLMUnavailable) as excinfo:
        client.complete(make_request())
    assert "BadRequestError" in str(excinfo.value)
    assert len(completion.calls) == 1
    assert sleeps == []


def test_litellm_never_fabricates_a_reply_when_provider_fails() -> None:
    """FR-R13: failure surfaces as an exception; nothing is returned."""
    completion = FakeCompletion([ValueError("authentication failed")])
    client = make_client(completion)
    with pytest.raises(LLMUnavailable):
        client.complete(make_request())


def test_litellm_requires_a_configured_model_before_calling_provider() -> None:
    """An empty model raises LLMUnavailable without touching the provider."""
    completion = FakeCompletion([])
    client = make_client(completion, model=None)
    with pytest.raises(LLMUnavailable, match="no LLM model configured"):
        client.complete(make_request(model=""))
    assert completion.calls == []


def test_litellm_rejects_replies_without_choices_or_tool_names() -> None:
    """Malformed provider replies become LLMUnavailable, never silent defaults."""
    no_choices = make_client(FakeCompletion([SimpleNamespace(choices=[])]))
    with pytest.raises(LLMUnavailable, match="no choices"):
        no_choices.complete(make_request())
    bad_call = provider_reply(tool_calls=[SimpleNamespace(id="c1", function=None)])
    no_name = make_client(FakeCompletion([bad_call]))
    with pytest.raises(LLMUnavailable, match="without a function name"):
        no_name.complete(make_request())


def test_litellm_classifies_transient_and_permanent_errors() -> None:
    """Transient classification covers timeouts, 429, 5xx and connection errors."""
    assert is_transient_error(TimeoutError("x"))
    assert is_transient_error(ConnectionError("x"))
    assert is_transient_error(_status_error("RateLimitError", 429))
    assert is_transient_error(_status_error("InternalServerError", 503))
    assert is_transient_error(_status_error("Unknown", 408))

    class NamedTimeout(Exception):
        pass

    NamedTimeout.__name__ = "APITimeoutError"
    assert is_transient_error(NamedTimeout("x"))
    assert not is_transient_error(_status_error("BadRequestError", 400))
    assert not is_transient_error(_status_error("AuthenticationError", 401))
    assert not is_transient_error(_status_error("NotFoundError", 404))
    assert not is_transient_error(ValueError("nope"))


# ---------------------------------------------------------------------------
# Construction and configuration
# ---------------------------------------------------------------------------


def test_litellm_from_config_copies_llm_config_values() -> None:
    """``from_config`` copies model, args, tool_choice and retry settings."""
    config = LLMConfig(
        model="test/model-b",
        base_url="https://provider.example/v1",
        api_key="sk-test-secret",
        args={"temperature": 0.3},
        tool_choice="auto",
        timeout_seconds=7,
        max_attempts=2,
    )
    client = LiteLLMClient.from_config(config)
    assert client.model == "test/model-b"
    assert client.base_url == "https://provider.example/v1"
    assert client.api_key == "sk-test-secret"
    assert client.args == {"temperature": 0.3}
    assert client.tool_choice == "auto"
    assert client.timeout_seconds == 7
    assert client.max_attempts == 2
    assert client.drop_params is True
    assert client.parallel_tool_calls is False
    assert "sk-test-secret" not in config.model_dump_json()
    assert "sk-test-secret" not in repr(config)


def test_litellm_sends_custom_base_url_key_and_openai_provider() -> None:
    """A custom base_url turns any model name into an OpenAI-compatible call."""
    completion = FakeCompletion([provider_reply(content="hi", finish_reason="stop")])
    client = make_client(
        completion,
        model="acme-fast-1",
        base_url="https://provider.example/v1",
        api_key="sk-test-secret",
    )
    client.complete(make_request(model="acme-fast-1"))
    sent = completion.calls[0]
    assert sent["base_url"] == "https://provider.example/v1"
    assert sent["api_key"] == "sk-test-secret"
    assert sent["custom_llm_provider"] == "openai"


def test_litellm_omits_provider_overrides_when_not_configured() -> None:
    """Without base_url/api_key the request keeps LiteLLM defaults."""
    completion = FakeCompletion([provider_reply(content="hi", finish_reason="stop")])
    client = make_client(completion)
    client.complete(make_request())
    sent = completion.calls[0]
    assert "base_url" not in sent
    assert "api_key" not in sent
    assert "custom_llm_provider" not in sent


def test_litellm_rejects_attempt_counts_above_four_or_invalid_timeout() -> None:
    """The hard cap of four attempts (FR-R13) and positive timeout are enforced."""
    with pytest.raises(ValueError, match="max_attempts"):
        LiteLLMClient("m", max_attempts=5)
    with pytest.raises(ValueError, match="max_attempts"):
        LiteLLMClient("m", max_attempts=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        LiteLLMClient("m", timeout_seconds=0)


def test_litellm_accepts_four_attempts_as_the_maximum() -> None:
    """Four attempts is allowed and is the documented ceiling."""
    client = LiteLLMClient("m", max_attempts=4)
    assert client.max_attempts == 4


def test_litellm_fallback_models_are_tried_in_order_after_permanent_failure() -> None:
    """A permanent failure on one model falls back to the next configured model."""
    completion = FakeCompletion(
        [
            _status_error("NotFoundError", 404),
            provider_reply(content="from backup", finish_reason="stop", model="backup-model"),
        ]
    )
    client = make_client(
        completion,
        sleeps=[],
        fallback_models=[" backup-model ", "backup-model"],
        cost_fn=lambda _r: None,
    )
    result = client.complete(make_request())
    assert result.content == "from backup"
    assert result.retries == 1
    assert [call["model"] for call in completion.calls] == ["test/model-a", "backup-model"]


def test_litellm_fallback_after_retries_and_all_models_fail_message() -> None:
    """Each model gets its retry budget; when all fail the error names each one."""
    sleeps: list[float] = []
    completion = FakeCompletion(
        [
            TimeoutError("p1"),
            _status_error("ServiceUnavailableError", 503),
            TimeoutError("b1"),
            TimeoutError("b2"),
        ]
    )
    client = make_client(
        completion,
        sleeps=sleeps,
        max_attempts=2,
        fallback_models=["backup-model"],
    )
    with pytest.raises(LLMUnavailable) as excinfo:
        client.complete(make_request())
    message = str(excinfo.value)
    assert "test/model-a" in message
    assert "backup-model" in message
    assert "2 attempts" in message
    assert [call["model"] for call in completion.calls] == [
        "test/model-a",
        "test/model-a",
        "backup-model",
        "backup-model",
    ]
    assert len(sleeps) == 2


def test_litellm_malformed_reply_falls_back_and_from_config_copies_models() -> None:
    """A malformed reply moves to the fallback; config copies the model chain."""
    completion = FakeCompletion(
        [
            SimpleNamespace(choices=[]),
            provider_reply(content="ok", finish_reason="stop", model="backup-model"),
        ]
    )
    client = make_client(completion, fallback_models=["backup-model"], cost_fn=lambda _r: None)
    assert client.complete(make_request()).content == "ok"
    assert [call["model"] for call in completion.calls] == ["test/model-a", "backup-model"]

    config = LLMConfig(model="primary", fallback_models=["backup", "third"])
    configured = LiteLLMClient.from_config(config)
    assert configured.model == "primary"
    assert configured.fallback_models == ["backup", "third"]


def test_litellm_explicit_request_model_skips_fallback_chain() -> None:
    """A request model different from the primary calls only that model."""
    completion = FakeCompletion([provider_reply(content="judge", finish_reason="stop")])
    client = make_client(completion, fallback_models=["backup-model"])
    client.complete(make_request(model="judge-model"))
    assert [call["model"] for call in completion.calls] == ["judge-model"]


def test_litellm_fallback_without_primary_uses_request_model_then_fallbacks() -> None:
    """Without a configured primary the request model starts the chain."""
    completion = FakeCompletion(
        [
            _status_error("BadRequestError", 400),
            provider_reply(content="ok", finish_reason="stop", model="backup-model"),
        ]
    )
    client = make_client(
        completion,
        model=None,
        sleeps=[],
        fallback_models=["backup-model"],
        cost_fn=lambda _r: None,
    )
    assert client.complete(make_request(model="requested")).content == "ok"
    assert [call["model"] for call in completion.calls] == ["requested", "backup-model"]


def _status_error(name: str, status_code: int) -> Exception:
    cls = type(name, (Exception,), {"status_code": status_code})
    return cls(f"{name} {status_code}")
