"""LiteLLM adapter for the model port (T1.6, FR-R13).

This is the only module allowed to import ``litellm``. It turns an
``LLMRequest`` into a provider call with an explicit timeout, retries
transient failures (timeout, 429, 5xx) with exponential backoff and jitter
for at most four attempts, raises ``LLMUnavailable`` for permanent failures
and never fabricates a reply to hide an error.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import litellm

from careagent.config import LLMConfig
from careagent.core.errors import LLMUnavailable
from careagent.core.models import LLMReply, LLMRequest, RawToolCall, Usage, canonical_json

Sleep = Callable[[float], None]
Rng = Callable[[], float]
Monotonic = Callable[[], float]
Completion = Callable[..., Any]
CostFn = Callable[[Any], float | None]

MAX_ATTEMPTS_LIMIT = 4
BACKOFF_BASE_SECONDS = 0.5
BACKOFF_CAP_SECONDS = 8.0
TRANSIENT_STATUS_CODES = frozenset({408, 409, 425, 429})
_TRANSIENT_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectError",
        "ConnectTimeout",
        "ConnectionError",
        "InternalServerError",
        "RateLimitError",
        "ReadTimeout",
        "RemoteProtocolError",
        "ServiceUnavailableError",
        "Timeout",
        "TimeoutError",
        "TimeoutException",
    }
)


def _status_code(exc: BaseException) -> int | None:
    """Best-effort HTTP status code carried by a provider exception."""
    for name in ("status_code", "code"):
        value = getattr(exc, name, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return code
    return None


def is_transient_error(exc: BaseException) -> bool:
    """Whether an exception from a provider is worth retrying (FR-R13)."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    code = _status_code(exc)
    if code is not None:
        return code in TRANSIENT_STATUS_CODES or 500 <= code <= 599
    return type(exc).__name__ in _TRANSIENT_NAMES


def backoff_delay(
    failed_attempt: int,
    rng: Rng,
    *,
    base: float = BACKOFF_BASE_SECONDS,
    cap: float = BACKOFF_CAP_SECONDS,
) -> float:
    """Exponential backoff with equal jitter after the 1-based failed attempt.

    The window doubles per failure (base, 2*base, 4*base, ...) up to ``cap``
    and the delay lands in ``[window / 2, window]`` so it never drops to zero.
    """
    exponent = max(failed_attempt - 1, 0)
    window = min(cap, base * (2**exponent))
    jitter = min(max(float(rng()), 0.0), 1.0)
    return window * (0.5 + 0.5 * jitter)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from a response object or mapping, treating None as missing."""
    if obj is None:
        return default
    value = obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)
    return default if value is None else value


def _tool_call_from_raw(raw: Any, index: int) -> RawToolCall:
    function = _field(raw, "function")
    name = _field(function, "name")
    if not isinstance(name, str) or not name:
        raise LLMUnavailable(
            f"model returned tool call #{index} without a function name; "
            "the provider reply cannot be used"
        )
    arguments = _field(function, "arguments", "{}")
    if isinstance(arguments, str):
        arguments_text = arguments
    elif isinstance(arguments, (Mapping, list)):
        arguments_text = canonical_json(arguments)
    else:
        raise LLMUnavailable(
            f"model returned tool call {name!r} with unsupported arguments "
            f"type {type(arguments).__name__}"
        )
    raw_id = _field(raw, "id")
    call_id = raw_id if isinstance(raw_id, str) and raw_id else f"call_{index + 1}"
    return RawToolCall(call_id=call_id, name=name, arguments=arguments_text)


class LiteLLMClient:
    """``LLMPort`` implementation backed by ``litellm.completion``."""

    def __init__(
        self,
        model: str | None,
        *,
        fallback_models: Sequence[str] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        args: Mapping[str, Any] | None = None,
        tool_choice: str = "required",
        timeout_seconds: int = 120,
        max_attempts: int = MAX_ATTEMPTS_LIMIT,
        drop_params: bool = True,
        parallel_tool_calls: bool = False,
        sleep: Sleep = time.sleep,
        rng: Rng = random.random,
        clock: Monotonic = time.monotonic,
        completion: Completion | None = None,
        cost_fn: CostFn | None = None,
    ) -> None:
        if not 1 <= max_attempts <= MAX_ATTEMPTS_LIMIT:
            raise ValueError(
                f"max_attempts must be between 1 and {MAX_ATTEMPTS_LIMIT} (FR-R13), "
                f"got {max_attempts}"
            )
        if timeout_seconds < 1:
            raise ValueError(f"timeout_seconds must be at least 1, got {timeout_seconds}")
        self.model = model.strip() if isinstance(model, str) and model.strip() else None
        self.fallback_models = _clean_models(fallback_models or ())
        self.base_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
        self.api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.args: dict[str, Any] = dict(args or {})
        self.tool_choice = tool_choice
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.drop_params = drop_params
        self.parallel_tool_calls = parallel_tool_calls
        self._sleep = sleep
        self._rng = rng
        self._clock = clock
        self._completion = completion
        self._cost_fn = cost_fn

    @classmethod
    def from_config(cls, config: LLMConfig) -> LiteLLMClient:
        """Build a client from the ``llm`` section of the application config."""
        return cls(
            config.model,
            fallback_models=config.fallback_models,
            base_url=config.base_url,
            api_key=config.api_key,
            args=config.args,
            tool_choice=config.tool_choice,
            timeout_seconds=config.timeout_seconds,
            max_attempts=config.max_attempts,
        )

    def build_kwargs(self, request: LLMRequest, *, model: str) -> dict[str, Any]:
        """Translate an ``LLMRequest`` into keyword arguments for the provider."""
        kwargs: dict[str, Any] = dict(self.args)
        kwargs.update(request.args)
        kwargs["model"] = model
        if self.base_url is not None:
            kwargs.setdefault("base_url", self.base_url)
            kwargs.setdefault("custom_llm_provider", "openai")
        if self.api_key is not None:
            kwargs.setdefault("api_key", self.api_key)
        kwargs["messages"] = [
            {"role": "system", "content": request.system_prompt},
            *request.messages,
        ]
        kwargs["tools"] = request.tools
        if request.tools:
            fallback = request.tool_choice or self.tool_choice
            kwargs.setdefault("tool_choice", fallback)
        kwargs["timeout"] = self.timeout_seconds
        kwargs["drop_params"] = self.drop_params
        kwargs.setdefault("parallel_tool_calls", self.parallel_tool_calls)
        kwargs.setdefault("num_retries", 0)
        return kwargs

    def _models_for_request(self, request: LLMRequest) -> list[str]:
        """Resolve the model chain for one request.

        An explicit request model that differs from the configured primary model
        (for example a benchmark judge model) uses only that model. Otherwise the
        primary model runs first and the fallback models follow in order.
        """
        requested = request.model.strip() if isinstance(request.model, str) else ""
        if requested and self.model and requested != self.model:
            return [requested]
        return _clean_models([self.model or requested, *self.fallback_models])

    def complete(self, request: LLMRequest) -> LLMReply:
        """Call the provider, retrying transient failures per FR-R13.

        Each model gets the retry budget in order. The first successful reply is
        returned; when all models fail, ``LLMUnavailable`` names every failure.
        """
        models = self._models_for_request(request)
        if not models:
            raise LLMUnavailable(
                "no LLM model configured: set LLM_MODEL in .env, llm.model in "
                "config/default.yaml or pass --model"
            )
        completion = self._completion if self._completion is not None else litellm.completion
        attempts_allowed = min(self.max_attempts, MAX_ATTEMPTS_LIMIT)
        failures: list[str] = []
        failed_calls = 0
        elapsed_seconds = 0.0
        last_exc: BaseException | None = None
        for model in models:
            kwargs = self.build_kwargs(request, model=model)
            for attempt in range(1, attempts_allowed + 1):
                started = self._clock()
                try:
                    response = completion(**kwargs)
                except Exception as exc:
                    elapsed_seconds += max(self._clock() - started, 0.0)
                    failed_calls += 1
                    last_exc = exc
                    if not is_transient_error(exc):
                        failures.append(
                            f"model call to {model!r} failed permanently "
                            f"({type(exc).__name__}: {exc})"
                        )
                        break
                    if attempt >= attempts_allowed:
                        failures.append(
                            f"model call to {model!r} failed after {attempts_allowed} attempts "
                            f"({type(exc).__name__}: {exc})"
                        )
                        break
                    self._sleep(backoff_delay(attempt, self._rng))
                    continue
                elapsed_seconds += max(self._clock() - started, 0.0)
                latency_ms = round(elapsed_seconds * 1000)
                try:
                    return self._parse_response(
                        response, latency_ms=latency_ms, retries=failed_calls
                    )
                except LLMUnavailable as exc:
                    last_exc = exc
                    failed_calls += 1
                    failures.append(str(exc))
                    break
        raise LLMUnavailable("; ".join(failures)) from last_exc

    # -- response parsing ---------------------------------------------------

    def _parse_response(self, response: Any, *, latency_ms: int, retries: int) -> LLMReply:
        choices = _field(response, "choices")
        if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
            raise LLMUnavailable("model provider returned a reply with no choices")
        choice = choices[0]
        message = _field(choice, "message")
        if message is None:
            raise LLMUnavailable("model provider returned a choice without a message")
        raw_content = _field(message, "content")
        content = raw_content if isinstance(raw_content, str) else None
        raw_calls = _field(message, "tool_calls", [])
        if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
            raise LLMUnavailable("model provider returned a malformed tool_calls field")
        tool_calls = [_tool_call_from_raw(raw, index) for index, raw in enumerate(raw_calls)]
        finish_reason = _field(choice, "finish_reason")
        usage = self._usage(response, latency_ms=latency_ms)
        return LLMReply(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            retries=retries,
        )

    def _usage(self, response: Any, *, latency_ms: int) -> Usage:
        raw_usage = _field(response, "usage")
        input_tokens = _as_int(_field(raw_usage, "prompt_tokens", 0))
        output_tokens = _as_int(_field(raw_usage, "completion_tokens", 0))
        details = _field(raw_usage, "prompt_tokens_details")
        cached_tokens = _as_int(_field(details, "cached_tokens", 0))
        if cached_tokens == 0:
            cached_tokens = _as_int(_field(raw_usage, "cache_read_input_tokens", 0))
        return Usage(
            llm_calls=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            cost_usd=self._cost(response),
            latency_ms=latency_ms,
        )

    def _cost(self, response: Any) -> float | None:
        """Extract the provider cost; unknown prices are ``None``, never ``0`` (FR-O3)."""
        cost_fn: CostFn = self._cost_fn if self._cost_fn is not None else _litellm_cost
        try:
            value = cost_fn(response)
        except Exception:
            return None
        return _as_float_or_none(value)


def _litellm_cost(response: Any) -> float | None:
    hidden = _field(response, "_hidden_params")
    hidden_cost = _field(hidden, "response_cost")
    if isinstance(hidden_cost, (int, float)) and not isinstance(hidden_cost, bool):
        return float(hidden_cost)
    cost: float | None = litellm.completion_cost(completion_response=response)
    return cost


def _clean_models(models: Iterable[str]) -> list[str]:
    """Strip blank and duplicate model names, keeping their order."""
    cleaned: list[str] = []
    for raw in models:
        if isinstance(raw, str):
            name = raw.strip()
            if name and name not in cleaned:
                cleaned.append(name)
    return cleaned


def _as_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float) and value >= 0:
        return int(value)
    return 0


def _as_float_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    if result != result:  # NaN
        return None
    return result


__all__ = [
    "BACKOFF_BASE_SECONDS",
    "BACKOFF_CAP_SECONDS",
    "MAX_ATTEMPTS_LIMIT",
    "LiteLLMClient",
    "backoff_delay",
    "is_transient_error",
]
