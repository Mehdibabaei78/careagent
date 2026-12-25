"""Plain-text rendering of traces for the CLI (FR-O7, T2.5).

Everything here returns a deterministic string and imports nothing from the
CLI layer, so golden tests can pin the exact output. ``render_show`` prints a
readable timeline where every blocked action is clearly marked ``BLOCKED``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from careagent.trace.events import TraceRecord
from careagent.trace.reader import SessionSummary, read_records, usage_for_step


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _short(text: Any, limit: int = 120) -> str:
    rendered = text if isinstance(text, str) else str(text)
    flat = " ".join(rendered.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3] + "..."


def _quoted(text: Any, limit: int = 120) -> str:
    return _compact(_short(text, limit))


def _field(payload: Mapping[str, Any], key: str, default: str = "-") -> str:
    value = payload.get(key)
    if value is None:
        return default
    return str(value)


def _format_usd(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"${float(value):.6f}"
    return "unknown"


def _verdict_of(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    verdict = payload.get("verdict")
    return verdict if isinstance(verdict, Mapping) else {}


def _is_blocked(record: TraceRecord) -> bool:
    verdict = _verdict_of(record.payload)
    return record.type == "guardrail.evaluated" and verdict.get("type") == "block"


def _llm_summary(payload: Mapping[str, Any]) -> str:
    parts = [
        f"stage={_field(payload, 'stage')}",
        f"model={_field(payload, 'model')}",
        (
            f"tokens={_field(payload, 'input_tokens', '0')}in/"
            f"{_field(payload, 'output_tokens', '0')}out/"
            f"{_field(payload, 'cached_tokens', '0')}cached"
        ),
        f"cost={_format_usd(payload.get('cost_usd'))}",
        f"latency={_field(payload, 'latency_ms', '0')}ms",
        f"finish={_field(payload, 'finish_reason')}",
        f"retries={_field(payload, 'retries', '0')}",
    ]
    content = payload.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(f"text={_quoted(content, 80)}")
    calls = payload.get("tool_calls")
    if isinstance(calls, list) and calls:
        names = []
        for call in calls:
            if isinstance(call, Mapping):
                names.append(str(call.get("name", "?")))
        parts.append(f"calls=[{', '.join(names)}]")
    return " ".join(parts)


def _guardrail_summary(payload: Mapping[str, Any]) -> str:
    verdict = _verdict_of(payload)
    stage = _field(payload, "stage")
    tool = _field(payload, "tool")
    kind = str(verdict.get("type", "unknown"))
    head = f"stage={stage} tool={tool}"
    if kind == "allow":
        return f"{head} verdict=allow"
    if kind == "block":
        return (
            f"BLOCKED {head} rule={_field(verdict, 'rule_id')} "
            f"reason={_quoted(verdict.get('reason', ''), 140)} next={_field(verdict, 'next')}"
        )
    if kind == "need_evidence":
        called = []
        calls = verdict.get("calls")
        if isinstance(calls, list):
            for call in calls:
                if isinstance(call, Mapping):
                    called.append(f"{call.get('tool', '?')}({_compact(call.get('arguments', {}))})")
        return f"NEED_EVIDENCE {head} rule={_field(verdict, 'rule_id')} calls=[{', '.join(called)}]"
    return f"{head} verdict={_compact(verdict)}"


def _summarize_payload(event_type: str, payload: Mapping[str, Any]) -> str:
    if event_type == "session.started":
        return (
            f"domain={_field(payload, 'domain')} model={_field(payload, 'model')} "
            f"prompt={_field(payload, 'prompt_version')} redacted={_field(payload, 'redacted')}"
        )
    if event_type == "session.ended":
        return f"reason={_field(payload, 'reason')}"
    if event_type == "observation.received":
        observation = _field(payload, "observation")
        if observation == "customer_said":
            return f"observation=customer_said text={_quoted(payload.get('text', ''))}"
        if observation == "tool_returned":
            error_mark = " error=true" if payload.get("is_error") else ""
            return (
                f"observation=tool_returned call={_field(payload, 'call_id')} "
                f"tool={_field(payload, 'tool')}{error_mark} "
                f"content={_quoted(payload.get('content', ''))}"
            )
        return f"observation={observation}"
    if event_type == "llm.completed":
        return _llm_summary(payload)
    if event_type == "llm.retried":
        return f"reason={_field(payload, 'reason')} stage={_field(payload, 'stage')}"
    if event_type == "react.thought":
        return f"tool={_field(payload, 'tool')} thought={_quoted(payload.get('thought', ''), 140)}"
    if event_type == "react.missing_thought":
        return (
            f"call={_field(payload, 'call_id')} content={_quoted(payload.get('content', ''), 80)}"
        )
    if event_type == "react.extra_calls_dropped":
        return (
            f"kept={_field(payload, 'kept')} dropped={_compact(payload.get('dropped', []))} "
            f"count={_field(payload, 'count')}"
        )
    if event_type == "action.proposed":
        return (
            f"call={_field(payload, 'call_id')} tool={_field(payload, 'tool')} "
            f"arguments={_compact(payload.get('arguments', {}))}"
        )
    if event_type == "guardrail.evaluated":
        return _guardrail_summary(payload)
    if event_type == "evidence.requested":
        return (
            f"rule={_field(payload, 'rule_id')} call={_field(payload, 'call_id')} "
            f"tool={_field(payload, 'tool')} arguments={_compact(payload.get('arguments', {}))}"
        )
    if event_type == "approval.requested":
        return (
            f"approval={_field(payload, 'approval_id')} tool={_field(payload, 'tool')} "
            f"arguments={_compact(payload.get('arguments', {}))} "
            f"expires_at={_field(payload, 'expires_at')}"
        )
    if event_type == "approval.shadowed":
        return (
            f"approval={_field(payload, 'approval_id')} tool={_field(payload, 'tool')} "
            f"would_require={_field(payload, 'would_require')}"
        )
    if event_type == "approval.decided":
        return (
            f"approval={_field(payload, 'approval_id')} status={_field(payload, 'status')} "
            f"arguments={_compact(payload.get('arguments'))} "
            f"reason={_quoted(payload.get('reason', ''), 80)}"
        )
    if event_type == "action.emitted":
        origin = _field(payload, "origin")
        approval = payload.get("approval_id")
        suffix = f" approval={approval}" if approval is not None else ""
        return (
            f"call={_field(payload, 'call_id')} tool={_field(payload, 'tool')} "
            f"arguments={_compact(payload.get('arguments', {}))} origin={origin}{suffix}"
        )
    if event_type == "message.emitted":
        return (
            f"call={_field(payload, 'call_id')} "
            f"message={_quoted(payload.get('message', ''))} "
            f"end_session={_field(payload, 'end_session')}"
        )
    if event_type == "handoff.created":
        handoff = _field(payload, "handoff_id")
        reason = _quoted(payload.get("reason", ""), 80)
        return f"handoff={handoff} reason={reason}"
    if event_type == "limit.reached":
        return (
            f"reason={_field(payload, 'reason')} action={_field(payload, 'action')} "
            f"detail={_quoted(payload.get('detail', ''), 100)}"
        )
    if event_type == "error.raised":
        return f"ERROR {_field(payload, 'error_type')}: {_quoted(payload.get('detail', ''), 140)}"
    return _compact(payload) if payload else ""


def render_list(sessions: Sequence[SessionSummary]) -> str:
    """Render one row per recorded session."""
    if not sessions:
        return "No sessions recorded."
    rows: list[tuple[str, ...]] = [
        ("RUN", "SESSION", "STEPS", "EVENTS", "MODEL", "PROMPT", "LAST"),
    ]
    for item in sessions:
        rows.append(
            (
                item.run_id,
                item.session_id,
                str(item.steps),
                str(item.events),
                item.model or "-",
                item.prompt_version or "-",
                item.last_ts,
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = []
    for index, row in enumerate(rows):
        cells = [row[i].ljust(widths[i]) for i in range(len(row) - 1)]
        cells.append(row[-1])
        lines.append("  ".join(cells).rstrip())
        if index == 0:
            lines.append("  ".join("-" * widths[i] for i in range(len(row))).rstrip())
    return "\n".join(lines)


def render_show(
    records: Sequence[TraceRecord],
    *,
    summary: SessionSummary | None = None,
) -> str:
    """Render the header and readable event timeline of one session."""
    if not records:
        return "No events recorded."
    first = records[0]
    session_id = summary.session_id if summary is not None else first.session_id
    run_id = summary.run_id if summary is not None else first.run_id
    model = summary.model if summary is not None else None
    prompt_version = summary.prompt_version if summary is not None else None
    steps = summary.steps if summary is not None else max(record.step for record in records)
    lines = [
        f"Session: {session_id}",
        f"Run: {run_id}",
        f"Model: {model or '-'}",
        f"Prompt: {prompt_version or '-'}",
        f"Steps: {steps}",
        f"Events: {len(records)}",
        "",
    ]
    width = max(len(record.type) for record in records)
    llm_steps: list[int] = []
    for record in records:
        if record.type == "llm.completed" and record.step not in llm_steps:
            llm_steps.append(record.step)
    for record in records:
        marker = "  BLOCKED" if _is_blocked(record) else ""
        detail = _summarize_payload(record.type, record.payload)
        line = f"[step {record.step:>2}] {record.type:<{width}}"
        if detail:
            line += f"  {detail}"
        lines.append(line + marker)
    for step in sorted(llm_steps):
        step_usage = usage_for_step(records, step)
        if step_usage.llm_calls > 1:
            lines.append(
                f"  step {step} total: calls={step_usage.llm_calls} "
                f"input={step_usage.input_tokens} output={step_usage.output_tokens} "
                f"cached={step_usage.cached_tokens} cost={_format_usd(step_usage.cost_usd)}"
            )
    return "\n".join(lines)


@dataclass(frozen=True)
class TraceStats:
    """Aggregate statistics over a set of sessions."""

    sessions: int
    runs: int
    steps: int
    events: int
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float | None
    blocked_actions: int
    errors: int
    limits_reached: int
    models: tuple[str, ...]


def compute_stats(sessions: Sequence[SessionSummary]) -> TraceStats:
    """Read every session and aggregate its usage, blocks, errors and limits."""
    run_ids: set[str] = set()
    steps = 0
    events = 0
    llm_calls = 0
    input_tokens = 0
    output_tokens = 0
    cached_tokens = 0
    cost: float | None = 0.0
    blocked = 0
    errors = 0
    limits = 0
    models: set[str] = set()
    for item in sessions:
        records = read_records(item.path)
        run_ids.add(item.run_id)
        steps += item.steps
        events += len(records)
        if item.model:
            models.add(item.model)
        for record in records:
            if record.type == "llm.completed":
                usage = usage_for_step([record], record.step)
                llm_calls += usage.llm_calls
                input_tokens += usage.input_tokens
                output_tokens += usage.output_tokens
                cached_tokens += usage.cached_tokens
                if usage.cost_usd is None:
                    cost = None
                elif cost is not None:
                    cost += usage.cost_usd
            elif _is_blocked(record):
                blocked += 1
            elif record.type == "error.raised":
                errors += 1
            elif record.type == "limit.reached":
                limits += 1
    return TraceStats(
        sessions=len(sessions),
        runs=len(run_ids),
        steps=steps,
        events=events,
        llm_calls=llm_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        cost_usd=cost,
        blocked_actions=blocked,
        errors=errors,
        limits_reached=limits,
        models=tuple(sorted(models)),
    )


def render_stats(stats: TraceStats) -> str:
    """Render aggregate trace statistics as a short report."""
    lines = [
        f"Sessions: {stats.sessions}",
        f"Runs: {stats.runs}",
        f"Steps: {stats.steps}",
        f"Events: {stats.events}",
        f"LLM calls: {stats.llm_calls}",
        (
            f"Tokens: {stats.input_tokens} input, {stats.output_tokens} output, "
            f"{stats.cached_tokens} cached"
        ),
        f"Cost: {_format_usd(stats.cost_usd)}",
        f"Blocked actions: {stats.blocked_actions}",
        f"Errors: {stats.errors}",
        f"Limits reached: {stats.limits_reached}",
        f"Models: {', '.join(stats.models) if stats.models else '-'}",
    ]
    return "\n".join(lines)
