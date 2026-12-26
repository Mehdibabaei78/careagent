"""Handoff packets created when the agent transfers to a human (FR-H11).

A packet is built from the private history and observed facts only: customer
identity, open and finished requests, executed writes, blocked attempts with
their reasons, and a link to the trace file.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from datetime import UTC
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from careagent.core.models import (
    AgentState,
    AssistantMessageItem,
    ToolKind,
    ToolResultItem,
    UserMessageItem,
)
from careagent.core.ports import Clock, SystemClock
from careagent.guard.facts import build_fact_store


class HandoffPacket(BaseModel):
    """The complete context a human agent needs to take over (FR-H11)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    handoff_id: str
    session_id: str
    domain: str
    created_at: str
    transfer_reason: str
    customer_identity: dict[str, Any]
    open_requests: list[str]
    finished_requests: list[str]
    executed_writes: list[dict[str, Any]]
    blocked_attempts: list[dict[str, Any]]
    trace_link: str | None = None


def _name_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        parts = [str(part) for part in value.values() if isinstance(part, str)]
        return " ".join(parts) if parts else None
    return None


def _collect_identity(records: Any) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Gather user/customer records from facts or raw result dictionaries."""
    users: dict[str, dict[str, Any]] = {}
    customers: dict[str, dict[str, Any]] = {}
    stack: list[Any] = [records]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
            continue
        if not isinstance(item, dict):
            continue
        user_id = item.get("user_id")
        if isinstance(user_id, str) and "name" in item:
            entry: dict[str, Any] = {"user_id": user_id}
            name = _name_text(item.get("name"))
            if name is not None:
                entry["name"] = name
            users.setdefault(user_id, entry)
        customer_id = item.get("customer_id")
        if isinstance(customer_id, str) and "name" in item:
            customer: dict[str, Any] = {"customer_id": customer_id}
            name = _name_text(item.get("name"))
            if name is not None:
                customer["name"] = name
            phone = item.get("phone_number")
            if isinstance(phone, str):
                customer["phone_number"] = phone
            customers.setdefault(customer_id, customer)
        stack.extend(item.values())
    return users, customers


def _identity(state: AgentState) -> dict[str, Any]:
    facts = build_fact_store(state.history, state.domain)
    raw_results: list[Any] = []
    for item in state.history:
        if isinstance(item, ToolResultItem):
            try:
                raw_results.append(json.loads(item.content))
            except (ValueError, TypeError):
                continue
    found_users, found_customers = _collect_identity([facts.facts, raw_results])
    identity: dict[str, Any] = {
        "users": list(found_users.values()),
        "customers": list(found_customers.values()),
    }
    if facts.authenticated_user is not None:
        identity["authenticated_user"] = facts.authenticated_user
    identified = facts.identified_customers
    if identified:
        identity["identified_customers"] = identified
    return identity


def _requests(state: AgentState) -> tuple[list[str], list[str]]:
    """Split customer messages into open and finished requests around the last reply."""
    last_reply_index = -1
    for index, item in enumerate(state.history):
        if isinstance(item, AssistantMessageItem) and item.content:
            last_reply_index = index
    finished: list[str] = []
    open_requests: list[str] = []
    for index, item in enumerate(state.history):
        if not isinstance(item, UserMessageItem):
            continue
        if index > last_reply_index:
            open_requests.append(item.text)
        else:
            finished.append(item.text)
    return open_requests, finished


def _paired_results(state: AgentState) -> list[tuple[str, dict[str, Any], ToolResultItem]]:
    pending: dict[str, tuple[str, dict[str, Any]]] = {}
    pairs: list[tuple[str, dict[str, Any], ToolResultItem]] = []
    for item in state.history:
        if isinstance(item, AssistantMessageItem):
            for call in item.tool_calls:
                try:
                    parsed = json.loads(call.arguments) if call.arguments else {}
                except ValueError:
                    parsed = {}
                pending[call.call_id] = (
                    call.name,
                    parsed if isinstance(parsed, dict) else {},
                )
        elif isinstance(item, ToolResultItem):
            found = pending.pop(item.call_id, None)
            if found is not None:
                pairs.append((found[0], found[1], item))
    return pairs


def _blocked_attempts(
    pairs: list[tuple[str, dict[str, Any], ToolResultItem]],
) -> list[dict[str, Any]]:
    attempts: list[dict[str, Any]] = []
    for tool, arguments, result in pairs:
        try:
            payload = json.loads(result.content)
        except (ValueError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        status = payload.get("status")
        if status not in ("blocked", "rejected", "expired"):
            continue
        entry: dict[str, Any] = {
            "tool": tool,
            "arguments": arguments,
            "status": status,
            "reason": str(payload.get("reason", "")),
        }
        rule = payload.get("rule") or payload.get("rule_id")
        if isinstance(rule, str):
            entry["rule_id"] = rule
        attempts.append(entry)
    return attempts


def _is_blocked_result(result: ToolResultItem) -> bool:
    try:
        payload = json.loads(result.content)
    except (ValueError, TypeError):
        return False
    return isinstance(payload, dict) and payload.get("status") in (
        "blocked",
        "rejected",
        "expired",
    )


def _executed_writes(
    pairs: list[tuple[str, dict[str, Any], ToolResultItem]],
    tool_kinds: dict[str, ToolKind] | None,
) -> list[dict[str, Any]]:
    writes: list[dict[str, Any]] = []
    for tool, arguments, result in pairs:
        if result.is_error or _is_blocked_result(result):
            continue
        kind = tool_kinds.get(tool) if tool_kinds is not None else ToolKind.WRITE
        if kind is not ToolKind.WRITE:
            continue
        writes.append({"tool": tool, "arguments": arguments})
    return writes


def build_handoff(
    state: AgentState,
    *,
    reason: str,
    trace_link: str | None = None,
    tool_kinds: dict[str, ToolKind] | None = None,
    clock: Clock | None = None,
    handoff_id: str | None = None,
) -> HandoffPacket:
    """Build a handoff packet from the session state (FR-H11)."""
    moment = (clock if clock is not None else SystemClock()).now()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    open_requests, finished = _requests(state)
    pairs = _paired_results(state)
    return HandoffPacket(
        handoff_id=handoff_id if handoff_id is not None else f"ho_{uuid.uuid4().hex}",
        session_id=state.session_id,
        domain=state.domain,
        created_at=moment.astimezone(UTC).isoformat(),
        transfer_reason=reason,
        customer_identity=_identity(state),
        open_requests=open_requests,
        finished_requests=finished,
        executed_writes=_executed_writes(pairs, tool_kinds),
        blocked_attempts=_blocked_attempts(pairs),
        trace_link=trace_link,
    )


TraceLink = str | Callable[[AgentState], str | None] | None


class FileHandoffStore:
    """Writes each handoff packet as JSON under one directory (FR-H11)."""

    def __init__(
        self,
        directory: str | Path,
        *,
        tool_kinds: dict[str, ToolKind] | None = None,
        clock: Clock | None = None,
        trace_link: TraceLink = None,
    ) -> None:
        self.directory = Path(directory)
        self._tool_kinds = tool_kinds
        self._clock = clock
        self._trace_link = trace_link
        self._lock = threading.Lock()
        self.packets: list[HandoffPacket] = []

    def create(self, state: AgentState, *, reason: str) -> str:
        """Build, persist and remember one handoff packet; return its id."""
        source = self._trace_link
        link: str | None = source(state) if callable(source) else source
        packet = build_handoff(
            state,
            reason=reason,
            trace_link=link,
            tool_kinds=self._tool_kinds,
            clock=self._clock,
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{packet.handoff_id}.json"
        path.write_text(packet.model_dump_json(indent=2), encoding="utf-8")
        with self._lock:
            self.packets.append(packet)
        return packet.handoff_id


__all__ = ["FileHandoffStore", "HandoffPacket", "build_handoff"]
