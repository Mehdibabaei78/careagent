"""Optional OpenTelemetry export of CareAgent sessions (FR-O10, T2.7).

The extra ``careagent[otel]`` turns a session's trace events into spans:

* ``invoke_agent careagent`` — one root span per session;
* ``chat {model}`` — one child per model call (``llm.completed``);
* ``execute_tool {tool}`` — one child per emitted tool call
  (``action.emitted`` until the matching tool result arrives).

The OpenTelemetry GenAI semantic conventions are still in Development status,
so every OpenTelemetry name used anywhere in CareAgent lives in this module.
Message and tool content are exported only when ``export_content=True`` is
passed explicitly. The package imports OpenTelemetry lazily: importing this
module never requires the optional extra, and constructing ``OtelTrace``
without it raises ``OtelUnavailableError``.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Final

from careagent.core.errors import CareAgentError
from careagent.core.models import TraceEvent
from careagent.core.ports import TracePort

# -- span names --------------------------------------------------------------

SPAN_INVOKE_AGENT: Final[str] = "invoke_agent careagent"
SPAN_CHAT_TEMPLATE: Final[str] = "chat {model}"
SPAN_EXECUTE_TOOL_TEMPLATE: Final[str] = "execute_tool {tool}"

OPERATION_INVOKE_AGENT: Final[str] = "invoke_agent"
OPERATION_CHAT: Final[str] = "chat"
OPERATION_EXECUTE_TOOL: Final[str] = "execute_tool"

# -- attribute names (GenAI semantic conventions, Development status) --------

ATTR_OPERATION_NAME: Final[str] = "gen_ai.operation.name"
ATTR_CONVERSATION_ID: Final[str] = "gen_ai.conversation.id"
ATTR_REQUEST_MODEL: Final[str] = "gen_ai.request.model"
ATTR_USAGE_INPUT_TOKENS: Final[str] = "gen_ai.usage.input_tokens"
ATTR_USAGE_OUTPUT_TOKENS: Final[str] = "gen_ai.usage.output_tokens"
ATTR_TOOL_NAME: Final[str] = "gen_ai.tool.name"
ATTR_TOOL_CALL_ID: Final[str] = "gen_ai.tool.call.id"

# Opt-in content attributes; only set when export_content is explicitly true.
ATTR_OUTPUT_MESSAGES: Final[str] = "gen_ai.output.messages"
ATTR_TOOL_CALL_ARGUMENTS: Final[str] = "gen_ai.tool.call.arguments"
ATTR_TOOL_CALL_RESULT: Final[str] = "gen_ai.tool.call.result"


class OtelUnavailableError(CareAgentError):
    """Raised when OpenTelemetry export is requested without the optional extra."""


def _otel_modules() -> tuple[Any, Any, Any]:
    """Import the OpenTelemetry API lazily; raise a helpful error when missing."""
    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.trace import Status, StatusCode
    except ImportError as exc:
        raise OtelUnavailableError(
            "OpenTelemetry is not installed; install the optional extra with "
            "'uv sync --extra otel' (or 'pip install careagent[otel]')"
        ) from exc
    return otel_trace, Status, StatusCode


def _as_int(value: Any) -> int:
    """Coerce a traced token count to int, defaulting to 0 for missing values."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _compact_json(value: Any) -> str:
    """Serialize content attributes as compact JSON."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class OtelTrace:
    """TracePort that exports spans for one session and forwards every event.

    The root span is opened lazily by the first event (normally
    ``session.started``) and closed by ``session.ended`` or ``close()``.
    Span creation never raises into the agent: export problems are counted and
    the session keeps running, mirroring the trace writer's FR-O9 contract.
    """

    def __init__(
        self,
        session_id: str,
        *,
        tracer: Any | None = None,
        downstream: TracePort | None = None,
        export_content: bool = False,
    ) -> None:
        otel_trace, status, status_code = _otel_modules()
        self.session_id = session_id
        self.export_content = export_content
        self.export_errors = 0
        self._status = status
        self._status_code = status_code
        self._tracer = tracer if tracer is not None else otel_trace.get_tracer("careagent")
        self._downstream = downstream
        self._set_span_in_context = otel_trace.set_span_in_context
        self._lock = threading.RLock()
        self._root: Any | None = None
        self._root_context: Any | None = None
        self._open_tools: dict[str, Any] = {}

    # -- TracePort -----------------------------------------------------------

    def emit(self, event: TraceEvent) -> None:
        """Forward the event, then mirror it as OpenTelemetry spans."""
        if self._downstream is not None:
            self._downstream.emit(event)
        try:
            with self._lock:
                self._export(event)
        except Exception:
            self.export_errors += 1

    # -- span management -----------------------------------------------------

    def _ensure_root(self) -> Any:
        if self._root is None:
            root = self._tracer.start_span(
                SPAN_INVOKE_AGENT,
                attributes={
                    ATTR_OPERATION_NAME: OPERATION_INVOKE_AGENT,
                    ATTR_CONVERSATION_ID: self.session_id,
                },
            )
            self._root = root
            self._root_context = self._set_span_in_context(root)
        return self._root

    def _start_child(self, name: str, attributes: dict[str, Any]) -> Any:
        self._ensure_root()
        return self._tracer.start_span(
            name,
            context=self._root_context,
            attributes=attributes,
        )

    def _export(self, event: TraceEvent) -> None:
        payload = event.payload
        if event.type == "session.started":
            self._ensure_root()
            return
        if event.type == "llm.completed":
            self._export_chat(payload)
            return
        if event.type == "action.emitted":
            self._export_tool_start(payload)
            return
        if event.type == "observation.received":
            self._export_tool_end(payload)
            return
        if event.type == "error.raised":
            root = self._ensure_root()
            detail = payload.get("detail")
            root.set_status(
                self._status(
                    self._status_code.ERROR,
                    str(detail) if detail is not None else None,
                )
            )
            return
        if event.type == "session.ended":
            self.close()

    def _export_chat(self, payload: dict[str, Any]) -> None:
        model = payload.get("model")
        model_name = model if isinstance(model, str) and model else "unknown"
        attributes: dict[str, Any] = {
            ATTR_OPERATION_NAME: OPERATION_CHAT,
            ATTR_CONVERSATION_ID: self.session_id,
            ATTR_REQUEST_MODEL: model_name,
            ATTR_USAGE_INPUT_TOKENS: _as_int(payload.get("input_tokens")),
            ATTR_USAGE_OUTPUT_TOKENS: _as_int(payload.get("output_tokens")),
        }
        if self.export_content:
            attributes[ATTR_OUTPUT_MESSAGES] = _compact_json(
                {
                    "content": payload.get("content"),
                    "tool_calls": payload.get("tool_calls", []),
                }
            )
        span = self._start_child(SPAN_CHAT_TEMPLATE.format(model=model_name), attributes)
        span.end()

    def _export_tool_start(self, payload: dict[str, Any]) -> None:
        call_id = payload.get("call_id")
        tool = payload.get("tool")
        if not isinstance(call_id, str) or not isinstance(tool, str):
            return
        attributes: dict[str, Any] = {
            ATTR_OPERATION_NAME: OPERATION_EXECUTE_TOOL,
            ATTR_CONVERSATION_ID: self.session_id,
            ATTR_TOOL_NAME: tool,
            ATTR_TOOL_CALL_ID: call_id,
        }
        if self.export_content:
            attributes[ATTR_TOOL_CALL_ARGUMENTS] = _compact_json(payload.get("arguments", {}))
        previous = self._open_tools.pop(call_id, None)
        if previous is not None:
            previous.end()
        span = self._start_child(SPAN_EXECUTE_TOOL_TEMPLATE.format(tool=tool), attributes)
        self._open_tools[call_id] = span

    def _export_tool_end(self, payload: dict[str, Any]) -> None:
        if payload.get("observation") != "tool_returned":
            return
        call_id = payload.get("call_id")
        if not isinstance(call_id, str):
            return
        span = self._open_tools.pop(call_id, None)
        if span is None:
            return
        if self.export_content:
            content = payload.get("content")
            span.set_attribute(
                ATTR_TOOL_CALL_RESULT,
                content if isinstance(content, str) else _compact_json(content),
            )
        if payload.get("is_error") is True:
            span.set_status(self._status(self._status_code.ERROR))
        span.end()

    def close(self) -> None:
        """End any open tool spans and the root span (idempotent)."""
        with self._lock:
            for span in self._open_tools.values():
                span.end()
            self._open_tools.clear()
            if self._root is not None:
                self._root.end()
            self._root = None
            self._root_context = None


__all__ = [
    "ATTR_CONVERSATION_ID",
    "ATTR_OPERATION_NAME",
    "ATTR_OUTPUT_MESSAGES",
    "ATTR_REQUEST_MODEL",
    "ATTR_TOOL_CALL_ARGUMENTS",
    "ATTR_TOOL_CALL_ID",
    "ATTR_TOOL_CALL_RESULT",
    "ATTR_TOOL_NAME",
    "ATTR_USAGE_INPUT_TOKENS",
    "ATTR_USAGE_OUTPUT_TOKENS",
    "OPERATION_CHAT",
    "OPERATION_EXECUTE_TOOL",
    "OPERATION_INVOKE_AGENT",
    "SPAN_CHAT_TEMPLATE",
    "SPAN_EXECUTE_TOOL_TEMPLATE",
    "SPAN_INVOKE_AGENT",
    "OtelTrace",
    "OtelUnavailableError",
]
