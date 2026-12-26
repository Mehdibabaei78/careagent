"""Limit checks for proposed calls and sessions (FR-G11)."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from careagent.core.models import (
    AgentState,
    AssistantMessageItem,
    Block,
    ToolCallProposal,
    ToolKind,
    ToolResultItem,
)

EVIDENCE_CAP = 12
READ_REPEAT_HINT = 4


def _signature(tool: str, arguments: dict[str, Any]) -> str:
    return json.dumps({"tool": tool, "arguments": arguments}, sort_keys=True, separators=(",", ":"))


def _resolve_calls(
    state: AgentState,
) -> list[tuple[str, dict[str, Any], ToolResultItem | None]]:
    """Every proposed tool call of the session with its result, in order."""
    resolved: list[tuple[str, dict[str, Any], ToolResultItem | None]] = []
    for item in state.history:
        if isinstance(item, AssistantMessageItem):
            for call in item.tool_calls:
                try:
                    parsed = json.loads(call.arguments) if call.arguments else {}
                except ValueError:
                    parsed = {}
                resolved.append((call.name, parsed if isinstance(parsed, dict) else {}, None))
        elif isinstance(item, ToolResultItem):
            for index in range(len(resolved) - 1, -1, -1):
                name, args, result = resolved[index]
                if result is None and name == item.tool:
                    resolved[index] = (name, args, item)
                    break
    return resolved


def check_limits(
    proposal: ToolCallProposal,
    state: AgentState,
    *,
    kinds: dict[str, ToolKind] | None = None,
    llm_calls_per_session: int | None = None,
    usd_per_session: float | None = None,
    minutes_per_session: int | None = None,
    clock: Any = None,
) -> Block | None:
    """Return a block verdict when a session limit or repeated failure applies."""
    if llm_calls_per_session is not None and state.counters.llm_calls >= llm_calls_per_session:
        return Block(
            rule_id="LIMIT-LLM-CALLS",
            reason=(
                f"session used {state.counters.llm_calls} of {llm_calls_per_session} model calls"
            ),
            next="Transfer the customer to a human agent with a short summary.",
        )
    if (
        usd_per_session is not None
        and state.usage.cost_usd is not None
        and state.usage.cost_usd >= usd_per_session
    ):
        return Block(
            rule_id="LIMIT-COST",
            reason=(
                f"session cost ${state.usage.cost_usd:.4f} reached the "
                f"cap of ${usd_per_session:.4f}"
            ),
            next="Transfer the customer to a human agent with a short summary.",
        )
    if minutes_per_session is not None and clock is not None:
        started = state.facts.facts.get("__started_at__")
        if isinstance(started, str):
            try:
                elapsed = (clock.now() - datetime.fromisoformat(started)).total_seconds()
            except ValueError:
                elapsed = 0.0
            if elapsed >= minutes_per_session * 60:
                return Block(
                    rule_id="LIMIT-TIME",
                    reason=(
                        f"session ran {elapsed:.0f}s, at or over the "
                        f"{minutes_per_session}-minute limit"
                    ),
                    next="Transfer the customer to a human agent with a short summary.",
                )
    wanted = _signature(proposal.tool, proposal.arguments)
    tool_kinds = kinds or {}
    write_after = False
    for name, args, result in reversed(_resolve_calls(state)):
        if result is None:
            continue
        if not result.is_error:
            if tool_kinds.get(name) is ToolKind.WRITE:
                write_after = True
            continue
        if not write_after and _signature(name, args) == wanted:
            return Block(
                rule_id="LIMIT-REPEAT-FAILED",
                reason="this exact call already failed and nothing changed since",
                next="Do not repeat the failing call. Change the arguments or explain the error.",
            )
    return None


def identical_successful_reads(proposal: ToolCallProposal, state: AgentState) -> int:
    """How many times this exact read already succeeded in the session."""
    wanted = _signature(proposal.tool, proposal.arguments)
    count = 0
    for name, args, result in _resolve_calls(state):
        if result is not None and not result.is_error and _signature(name, args) == wanted:
            count += 1
    return count


def read_repeat_hint(
    proposal: ToolCallProposal, state: AgentState, kinds: dict[str, ToolKind]
) -> str | None:
    """Hint after four identical successful reads; does not block (FR-G11)."""
    if kinds.get(proposal.tool) is not ToolKind.READ:
        return None
    if identical_successful_reads(proposal, state) >= READ_REPEAT_HINT:
        return (
            f"You already read {proposal.tool!r} with these arguments "
            f"{READ_REPEAT_HINT} times. Use the result you have."
        )
    return None


def session_limit_reason(
    state: AgentState,
    *,
    llm_calls_per_session: int,
    usd_per_session: float,
    started_at: datetime | None,
    now: datetime | None,
    minutes_per_session: int,
) -> str | None:
    """Return the first exceeded session limit name, or None."""
    if state.counters.llm_calls >= llm_calls_per_session:
        return "llm_calls_per_session"
    if state.usage.cost_usd is not None and state.usage.cost_usd >= usd_per_session:
        return "usd_per_session"
    if started_at is not None and now is not None:
        elapsed = (now - started_at).total_seconds()
        if elapsed >= minutes_per_session * 60:
            return "minutes_per_session"
    return None
