"""Tests for the optional OpenTelemetry exporter (T2.7)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from careagent.core.errors import CareAgentError
from careagent.core.models import TraceEvent
from careagent.trace.otel import (
    ATTR_CONVERSATION_ID,
    ATTR_OPERATION_NAME,
    ATTR_OUTPUT_MESSAGES,
    ATTR_REQUEST_MODEL,
    ATTR_TOOL_CALL_ARGUMENTS,
    ATTR_TOOL_CALL_ID,
    ATTR_TOOL_CALL_RESULT,
    ATTR_TOOL_NAME,
    ATTR_USAGE_INPUT_TOKENS,
    ATTR_USAGE_OUTPUT_TOKENS,
    OPERATION_CHAT,
    OPERATION_EXECUTE_TOOL,
    OPERATION_INVOKE_AGENT,
    SPAN_INVOKE_AGENT,
    OtelTrace,
    OtelUnavailableError,
)

OtelSetup = tuple[TracerProvider, InMemorySpanExporter, Any]


def _event(event_type: str, payload: dict[str, Any] | None = None) -> TraceEvent:
    return TraceEvent(
        type=event_type,
        payload=payload or {},
        step=0,
        span_id="a1",
        parent_span_id=None,
    )


def _attrs(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def _content_events() -> list[TraceEvent]:
    return [
        _event("session.started"),
        _event(
            "llm.completed",
            {
                "model": "gpt-test",
                "input_tokens": 120,
                "output_tokens": 30,
                "content": "looking you up",
                "tool_calls": [
                    {
                        "call_id": "c1",
                        "name": "get_user",
                        "arguments": '{"user_id":"u1"}',
                    }
                ],
            },
        ),
        _event(
            "action.emitted",
            {"call_id": "c1", "tool": "get_user", "arguments": {"user_id": "u1"}},
        ),
        _event(
            "observation.received",
            {
                "observation": "tool_returned",
                "call_id": "c1",
                "tool": "get_user",
                "content": '{"name":"Ada"}',
                "is_error": False,
            },
        ),
        _event(
            "action.emitted",
            {"call_id": "c2", "tool": "lookup_order", "arguments": {"b": 1, "a": 2}},
        ),
        _event(
            "observation.received",
            {
                "observation": "tool_returned",
                "call_id": "c2",
                "tool": "lookup_order",
                "content": {"b": 1, "a": [1, 2]},
                "is_error": False,
            },
        ),
        _event("session.ended"),
    ]


@pytest.fixture
def otel_spans() -> Iterator[OtelSetup]:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    yield provider, exporter, provider.get_tracer("careagent-tests")
    provider.shutdown()


def test_otel_exports_session_span_tree(otel_spans: OtelSetup) -> None:
    """A session is exported as a root span with chat and tool children (T2.7, FR-O10)."""
    _, exporter, tracer = otel_spans
    otel = OtelTrace("sess-otel-1", tracer=tracer)
    otel.emit(_event("session.started"))
    otel.emit(
        _event(
            "llm.completed",
            {
                "model": "gpt-test",
                "input_tokens": 120,
                "output_tokens": 30,
                "content": "looking you up",
                "tool_calls": [{"call_id": "c1", "name": "get_user", "arguments": "{}"}],
            },
        )
    )
    otel.emit(
        _event(
            "action.emitted",
            {"call_id": "c1", "tool": "get_user", "arguments": {"user_id": "u1"}},
        )
    )
    otel.emit(
        _event(
            "observation.received",
            {
                "observation": "tool_returned",
                "call_id": "c1",
                "tool": "get_user",
                "content": '{"name":"Ada"}',
                "is_error": False,
            },
        )
    )
    otel.emit(_event("session.ended"))

    spans = exporter.get_finished_spans()
    by_name = {span.name: span for span in spans}
    assert len(spans) == 3
    assert set(by_name) == {SPAN_INVOKE_AGENT, "chat gpt-test", "execute_tool get_user"}

    root = by_name[SPAN_INVOKE_AGENT]
    assert root.parent is None
    assert _attrs(root) == {
        ATTR_OPERATION_NAME: OPERATION_INVOKE_AGENT,
        ATTR_CONVERSATION_ID: "sess-otel-1",
    }
    assert root.status.status_code is StatusCode.UNSET

    chat = by_name["chat gpt-test"]
    assert chat.parent is not None
    assert chat.parent.span_id == root.context.span_id
    assert _attrs(chat) == {
        ATTR_OPERATION_NAME: OPERATION_CHAT,
        ATTR_CONVERSATION_ID: "sess-otel-1",
        ATTR_REQUEST_MODEL: "gpt-test",
        ATTR_USAGE_INPUT_TOKENS: 120,
        ATTR_USAGE_OUTPUT_TOKENS: 30,
    }
    assert chat.status.status_code is StatusCode.UNSET

    tool = by_name["execute_tool get_user"]
    assert tool.parent is not None
    assert tool.parent.span_id == root.context.span_id
    assert _attrs(tool) == {
        ATTR_OPERATION_NAME: OPERATION_EXECUTE_TOOL,
        ATTR_CONVERSATION_ID: "sess-otel-1",
        ATTR_TOOL_NAME: "get_user",
        ATTR_TOOL_CALL_ID: "c1",
    }
    assert tool.status.status_code is StatusCode.UNSET


def test_otel_chat_span_defaults_unknown_model_and_zero_usage(otel_spans: OtelSetup) -> None:
    """Missing models become 'unknown' and invalid token counts become zero (T2.7, FR-O10)."""
    _, exporter, tracer = otel_spans
    otel = OtelTrace("sess-otel-2", tracer=tracer)
    otel.emit(_event("session.started"))
    for payload in (
        {"input_tokens": None, "output_tokens": "120"},
        {"model": "", "input_tokens": "120", "output_tokens": None},
        {"model": 42, "input_tokens": True, "output_tokens": False},
    ):
        otel.emit(_event("llm.completed", payload))
    otel.close()

    spans = [span for span in exporter.get_finished_spans() if span.name != SPAN_INVOKE_AGENT]
    assert [span.name for span in spans] == ["chat unknown"] * 3
    for span in spans:
        attrs = _attrs(span)
        assert attrs[ATTR_REQUEST_MODEL] == "unknown"
        assert attrs[ATTR_USAGE_INPUT_TOKENS] == 0
        assert attrs[ATTR_USAGE_OUTPUT_TOKENS] == 0


def test_otel_content_attributes_require_explicit_opt_in(otel_spans: OtelSetup) -> None:
    """Message and tool content are exported only with export_content=True (T2.7, FR-O10)."""
    _, exporter, tracer = otel_spans
    events = _content_events()

    quiet = OtelTrace("sess-quiet", tracer=tracer)
    for event in events:
        quiet.emit(event)
    quiet.close()
    for span in exporter.get_finished_spans():
        attrs = _attrs(span)
        assert ATTR_OUTPUT_MESSAGES not in attrs
        assert ATTR_TOOL_CALL_ARGUMENTS not in attrs
        assert ATTR_TOOL_CALL_RESULT not in attrs

    exporter.clear()
    loud = OtelTrace("sess-loud", tracer=tracer, export_content=True)
    for event in events:
        loud.emit(event)
    loud.close()
    spans = exporter.get_finished_spans()
    by_name = {span.name: span for span in spans}
    assert len(spans) == 4

    chat = _attrs(by_name["chat gpt-test"])
    assert chat[ATTR_OUTPUT_MESSAGES] == (
        '{"content":"looking you up","tool_calls":'
        '[{"arguments":"{\\"user_id\\":\\"u1\\"}","call_id":"c1","name":"get_user"}]}'
    )
    user_tool = _attrs(by_name["execute_tool get_user"])
    assert user_tool[ATTR_TOOL_CALL_ARGUMENTS] == '{"user_id":"u1"}'
    assert user_tool[ATTR_TOOL_CALL_RESULT] == '{"name":"Ada"}'
    order_tool = _attrs(by_name["execute_tool lookup_order"])
    assert order_tool[ATTR_TOOL_CALL_ARGUMENTS] == '{"a":2,"b":1}'
    assert order_tool[ATTR_TOOL_CALL_RESULT] == '{"a":[1,2],"b":1}'


def test_otel_marks_tool_and_root_errors(otel_spans: OtelSetup) -> None:
    """Tool errors and raised errors set ERROR status with the detail (T2.7, FR-O10)."""
    _, exporter, tracer = otel_spans
    otel = OtelTrace("sess-err", tracer=tracer)
    otel.emit(_event("session.started"))
    otel.emit(_event("action.emitted", {"call_id": "c-fail", "tool": "cancel_reservation"}))
    otel.emit(
        _event(
            "observation.received",
            {
                "observation": "tool_returned",
                "call_id": "c-fail",
                "tool": "cancel_reservation",
                "content": "not allowed",
                "is_error": True,
            },
        )
    )
    otel.emit(_event("error.raised", {"error_type": "LLMUnavailable", "detail": "model down"}))
    otel.emit(_event("session.ended"))
    otel.close()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    tool = by_name["execute_tool cancel_reservation"]
    assert tool.status.status_code is StatusCode.ERROR
    assert tool.status.description is None
    root = by_name[SPAN_INVOKE_AGENT]
    assert root.status.status_code is StatusCode.ERROR
    assert root.status.description == "model down"

    exporter.clear()
    silent = OtelTrace("sess-err-2", tracer=tracer)
    silent.emit(_event("error.raised"))
    silent.close()
    root = exporter.get_finished_spans()[0]
    assert root.name == SPAN_INVOKE_AGENT
    assert root.status.status_code is StatusCode.ERROR
    assert root.status.description is None


class _CollectingSink:
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def emit(self, event: TraceEvent) -> None:
        self.events.append(event)


class _BrokenTracer:
    def start_span(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError("exporter offline")


def test_otel_counts_export_errors_and_forwards_downstream() -> None:
    """Export failures are counted and downstream events still flow (T2.7, FR-O10)."""
    sink = _CollectingSink()
    otel = OtelTrace("sess-broken", tracer=_BrokenTracer(), downstream=sink)
    events = [
        _event("session.started"),
        _event("llm.completed", {"model": "m", "input_tokens": 1, "output_tokens": 2}),
        _event("session.ended"),
    ]
    for event in events:
        otel.emit(event)
    assert otel.export_errors == 2
    assert sink.events == events
    otel.close()
    assert otel.export_errors == 2


def test_otel_close_is_idempotent_and_ends_open_tools(otel_spans: OtelSetup) -> None:
    """close() ends spans left open by an interrupted turn and is idempotent (T2.7, FR-O10)."""
    _, exporter, tracer = otel_spans
    otel = OtelTrace("sess-open", tracer=tracer)
    otel.emit(_event("session.started"))
    otel.emit(_event("action.emitted", {"call_id": "c-open", "tool": "get_user"}))
    assert exporter.get_finished_spans() == ()
    otel.close()
    first = exporter.get_finished_spans()
    by_name = {span.name: span for span in first}
    assert set(by_name) == {SPAN_INVOKE_AGENT, "execute_tool get_user"}
    tool = by_name["execute_tool get_user"]
    assert tool.end_time is not None
    root = by_name[SPAN_INVOKE_AGENT]
    assert root.end_time is not None
    otel.close()
    assert exporter.get_finished_spans() == first


def test_otel_without_extra_raises_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constructing OtelTrace without the otel extra explains how to install it (T2.7, FR-O10)."""
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", None)
    with pytest.raises(OtelUnavailableError) as excinfo:
        OtelTrace("sess-missing")
    assert str(excinfo.value) == (
        "OpenTelemetry is not installed; install the optional extra with "
        "'uv sync --extra otel' (or 'pip install careagent[otel]')"
    )
    assert isinstance(excinfo.value, CareAgentError)
