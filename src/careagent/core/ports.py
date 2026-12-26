"""Ports the core depends on, plus pass-through defaults for early phases."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol

from careagent.core.models import (
    AgentState,
    Allow,
    ApprovalOutcome,
    ApprovalRequest,
    GuardVerdict,
    LLMReply,
    LLMRequest,
    ToolCallProposal,
    TraceEvent,
)


class LLMPort(Protocol):
    """A chat model that returns one reply per request."""

    def complete(self, request: LLMRequest) -> LLMReply: ...


class TracePort(Protocol):
    """Sink for structured session events."""

    def emit(self, event: TraceEvent) -> None: ...


class ApprovalPort(Protocol):
    """Human-in-the-loop approval transport."""

    def request(self, req: ApprovalRequest) -> ApprovalOutcome:  # Pending | Decided | Shadowed
        ...

    def consume(self, approval_id: str, action_hash: str) -> None: ...


class Clock(Protocol):
    """Source of the current time."""

    def now(self) -> datetime: ...


class GuardPort(Protocol):
    """Decides whether a proposed tool action may be emitted."""

    def evaluate(self, proposal: ToolCallProposal, state: AgentState) -> GuardVerdict: ...


class OutputGuardPort(Protocol):
    """Decides whether a message may be shown to the customer."""

    def evaluate(self, message: str, state: AgentState) -> GuardVerdict: ...


class ApprovalPolicyPort(Protocol):
    """Decides whether an allowed action needs human approval before it is emitted."""

    def required(self, proposal: ToolCallProposal, state: AgentState) -> bool: ...


class StateStorePort(Protocol):
    """Persists a paused ``AgentState`` so it survives a process restart (FR-H8)."""

    def save_state(self, state: AgentState) -> None: ...


class HandoffPort(Protocol):
    """Creates a handoff packet when the agent transfers to a human (FR-H11)."""

    def create(self, state: AgentState, *, reason: str) -> str: ...


class SystemClock:
    """Wall clock in UTC."""

    def now(self) -> datetime:
        return datetime.now(UTC)


class AllowAllGuard:
    """Phase 1 pass-through guard."""

    def evaluate(self, proposal: ToolCallProposal, state: AgentState) -> GuardVerdict:
        del proposal, state
        return Allow()


class AllowAllOutputGuard:
    """Phase 1 pass-through output guard."""

    def evaluate(self, message: str, state: AgentState) -> GuardVerdict:
        del message, state
        return Allow()


class NoApprovalPolicy:
    """Phase 1 pass-through approval policy: nothing needs approval."""

    def required(self, proposal: ToolCallProposal, state: AgentState) -> bool:
        del proposal, state
        return False


class NullTrace:
    """Trace sink that discards events (used in tests and before Phase 2)."""

    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def emit(self, event: TraceEvent) -> None:
        self.events.append(event)
