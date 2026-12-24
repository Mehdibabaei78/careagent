"""Data contracts shared by the core, adapters and drivers (Appendix C).

Every model forbids extra fields. All models are frozen except ``AgentState``,
which is mutable and must round-trip through JSON (FR-R11).
"""

from __future__ import annotations

import json
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolKind(StrEnum):
    """What a tool does."""

    READ = "read"
    WRITE = "write"
    GENERIC = "generic"
    TRANSFER = "transfer"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolSpec(_Frozen):
    """One tool exposed to the model."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema without `thought`
    kind: ToolKind


# ---------------------------------------------------------------------------
# Observations (driver -> core)
# ---------------------------------------------------------------------------


class CustomerSaid(_Frozen):
    """A message said by the customer."""

    type: Literal["customer_said"] = "customer_said"
    text: str


class ToolReturned(_Frozen):
    """The result of a tool call executed by the driver."""

    type: Literal["tool_returned"] = "tool_returned"
    call_id: str
    content: str
    is_error: bool = False


Observation = Annotated[CustomerSaid | ToolReturned, Field(discriminator="type")]


class RawToolCall(_Frozen):
    """A tool call exactly as the model produced it (arguments are raw JSON)."""

    call_id: str
    name: str
    arguments: str = "{}"


# ---------------------------------------------------------------------------
# Agent state (mutable, JSON-serializable)
# ---------------------------------------------------------------------------


class UserMessageItem(_Frozen):
    type: Literal["user"] = "user"
    text: str


class AssistantMessageItem(_Frozen):
    type: Literal["assistant"] = "assistant"
    content: str | None = None
    thought: str | None = None
    tool_calls: list[RawToolCall] = Field(default_factory=list)


class ToolResultItem(_Frozen):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    tool: str
    content: str
    is_error: bool = False


class FeedbackItem(_Frozen):
    """Internal feedback from the core, guard or approval flow (not from the customer)."""

    type: Literal["feedback"] = "feedback"
    text: str


HistoryItem = Annotated[
    UserMessageItem | AssistantMessageItem | ToolResultItem | FeedbackItem,
    Field(discriminator="type"),
]


class FactStoreData(_Frozen):
    """Private facts learned from tool results and the customer."""

    facts: dict[str, Any] = Field(default_factory=dict)


class ConfirmationState(_Frozen):
    """The latest customer confirmation verdict."""

    status: Literal["none", "confirmed", "denied", "unclear"] = "none"
    last_message: str | None = None


class Counters(_Frozen):
    """Per-session counters."""

    llm_calls: int = 0
    env_errors: int = 0
    blocks_by_action: dict[str, int] = Field(default_factory=dict)
    fallbacks: int = 0


class Usage(_Frozen):
    """Token, cost and latency accounting. A ``None`` cost is contagious when summed."""

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float | None = 0.0
    latency_ms: int = 0

    def plus(self, other: Usage) -> Usage:
        """Return the element-wise sum, keeping ``cost_usd`` unknown if either side is."""
        cost: float | None
        if self.cost_usd is None or other.cost_usd is None:
            cost = None
        else:
            cost = self.cost_usd + other.cost_usd
        return Usage(
            llm_calls=self.llm_calls + other.llm_calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            cost_usd=cost,
            latency_ms=self.latency_ms + other.latency_ms,
        )


class Phase(StrEnum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    TRANSFERRING = "transferring"
    ENDED = "ended"


class ToolCallProposal(_Frozen):
    """One validated action proposed by the model (or pending after evidence/approval)."""

    call_id: str
    tool: str
    arguments: dict[str, Any]
    thought: str | None = None


class AgentState(BaseModel):
    """Complete mutable state of one session."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    session_id: str
    domain: str
    phase: Phase = Phase.RUNNING
    step: int = 0
    history: list[HistoryItem]
    facts: FactStoreData
    pending: ToolCallProposal | None = None
    pending_approval_id: str | None = None
    confirmation: ConfirmationState
    counters: Counters
    usage: Usage

    def to_json(self) -> str:
        """Serialize the whole state to JSON."""
        return self.model_dump_json()

    @classmethod
    def from_json(cls, raw: str) -> AgentState:
        """Deserialize a state written by ``to_json``."""
        return cls.model_validate_json(raw)


# ---------------------------------------------------------------------------
# Results (core -> driver)
# ---------------------------------------------------------------------------


class Respond(_Frozen):
    type: Literal["respond"] = "respond"
    message: str
    usage: Usage
    end_session: bool = False


class CallTool(_Frozen):
    type: Literal["call_tool"] = "call_tool"
    call_id: str
    tool: str
    arguments: dict[str, Any]  # never contains `thought`
    origin: Literal["model", "guard"]
    usage: Usage


class AwaitApproval(_Frozen):
    type: Literal["await_approval"] = "await_approval"
    approval_id: str
    expires_at: datetime


class Fail(_Frozen):
    type: Literal["fail"] = "fail"
    error_type: str
    detail: str


StepResult = Annotated[Respond | CallTool | AwaitApproval | Fail, Field(discriminator="type")]


# ---------------------------------------------------------------------------
# Guard verdicts
# ---------------------------------------------------------------------------


class EvidenceCall(_Frozen):
    """A READ call the guard asks for before it can decide."""

    call_id: str
    tool: str
    arguments: dict[str, Any]


class Allow(_Frozen):
    type: Literal["allow"] = "allow"


class Block(_Frozen):
    type: Literal["block"] = "block"
    rule_id: str
    reason: str
    next: str


class NeedEvidence(_Frozen):
    type: Literal["need_evidence"] = "need_evidence"
    rule_id: str
    calls: list[EvidenceCall]


GuardVerdict = Annotated[Allow | Block | NeedEvidence, Field(discriminator="type")]


# ---------------------------------------------------------------------------
# LLM requests and replies
# ---------------------------------------------------------------------------


class LLMRequest(_Frozen):
    """Everything one provider call needs."""

    model: str
    system_prompt: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    tool_choice: str = "required"
    args: dict[str, Any] = Field(default_factory=dict)
    session_id: str
    step: int


class LLMReply(_Frozen):
    """The parsed reply of one provider call."""

    content: str | None = None
    tool_calls: list[RawToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    finish_reason: str | None = None
    retries: int = 0


# ---------------------------------------------------------------------------
# Trace events
# ---------------------------------------------------------------------------


class TraceEvent(_Frozen):
    """One trace event before the writer adds the envelope fields."""

    type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    step: int = 0
    span_id: str = "a1"
    parent_span_id: str | None = "a0"


# ---------------------------------------------------------------------------
# Approvals
# ---------------------------------------------------------------------------


class ApprovalRequest(_Frozen):
    """What a human reviewer needs to decide about one proposed action."""

    approval_id: str
    session_id: str
    step: int
    tool: str
    arguments: dict[str, Any]
    action_hash: str
    amount_usd: float | None = None
    risk_reason: str = ""
    guard_results: list[GuardVerdict] = Field(default_factory=list)
    facts_used: dict[str, Any] = Field(default_factory=dict)
    thought: str | None = None
    last_customer_message: str | None = None
    created_at: datetime
    expires_at: datetime


class ApprovalPending(_Frozen):
    type: Literal["pending"] = "pending"
    approval_id: str


class ApprovalDecided(_Frozen):
    type: Literal["decided"] = "decided"
    approval_id: str
    status: Literal["approved", "rejected", "edited", "expired"]
    arguments: dict[str, Any] | None = None
    reason: str | None = None


class ApprovalShadowed(_Frozen):
    type: Literal["shadowed"] = "shadowed"
    approval_id: str
    would_require: bool = True


ApprovalOutcome = Annotated[
    ApprovalPending | ApprovalDecided | ApprovalShadowed, Field(discriminator="type")
]


class ApprovalDecision(BaseModel):
    """A human decision handed to ``resume``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["approved", "rejected", "edited", "expired"]
    approval_id: str
    arguments: dict[str, Any] | None = None
    reason: str | None = None

    @classmethod
    def from_outcome(cls, outcome: ApprovalDecided) -> ApprovalDecision:
        """Convert a decided approval outcome to a ``resume`` decision."""
        return cls(
            type=outcome.status,
            approval_id=outcome.approval_id,
            arguments=outcome.arguments,
            reason=outcome.reason,
        )


def canonical_json(value: Any) -> str:
    """Stable JSON used for hashing actions."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
