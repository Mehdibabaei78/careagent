"""Shared pieces of guardrail rules: context, verdict helpers and base rules."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from careagent.core.models import (
    AgentState,
    Allow,
    Block,
    EvidenceCall,
    GuardVerdict,
    NeedEvidence,
)
from careagent.guard.facts import FactStore

RuleMode = Literal["enforce", "monitor", "off"]
RuleCategory = Literal["identity", "domain", "confirmation"]


@dataclass
class RuleContext:
    """Everything a rule may look at: observed facts and the pending action."""

    domain: str
    tool: str
    arguments: dict[str, Any]
    facts: FactStore
    state: AgentState
    policy_time: datetime | None
    confirmation: str = "none"
    flags: list[dict[str, str]] = field(default_factory=list)

    def flag(self, detail: str) -> None:
        """Record a non-blocking flag (traced as guardrail.flagged)."""
        self.flags.append({"rule_id": "", "detail": detail})


RuleCheck = Callable[[RuleContext], GuardVerdict]


@dataclass(frozen=True)
class RuleSpec:
    """One registered rule: id, affected tools, pipeline category and mode."""

    id: str
    tools: tuple[str, ...] | None  # None means every write tool
    category: RuleCategory
    default_mode: RuleMode
    check: RuleCheck

    def applies_to(self, tool: str) -> bool:
        return self.tools is None or tool in self.tools


def allow() -> Allow:
    return Allow()


def block(reason: str, next_step: str) -> Block:
    return Block(rule_id="", reason=reason, next=next_step)


def need(*calls: EvidenceCall) -> NeedEvidence:
    return NeedEvidence(rule_id="", calls=list(calls))


def _need_verdict(pending: NeedEvidence | None) -> GuardVerdict:
    """Narrow a helper's optional pending verdict to a full guard verdict."""
    return pending if pending is not None else allow()


def ev(tool: str, **arguments: Any) -> EvidenceCall:
    return EvidenceCall(call_id="", tool=tool, arguments=arguments)


def require_confirmation(ctx: RuleContext) -> GuardVerdict:
    """GEN-CONFIRM: the latest customer message must affirm the agent's message."""
    if ctx.confirmation == "confirmed":
        return allow()
    return block(
        reason=(
            "the customer has not explicitly confirmed this action yet "
            f"(verdict: {ctx.confirmation})"
        ),
        next_step=(
            "Use respond_to_user to list the exact details of this action to the customer "
            "and ask for an explicit yes before calling any write tool."
        ),
    )


BASE_CONFIRM_AIRLINE = RuleSpec(
    id="GEN-CONFIRM",
    tools=None,
    category="confirmation",
    default_mode="enforce",
    check=require_confirmation,
)

BASE_CONFIRM_RETAIL = RuleSpec(
    id="GEN-CONFIRM",
    tools=None,
    category="confirmation",
    default_mode="enforce",
    check=require_confirmation,
)

# Telecom: the policy does not ask for confirmation; monitor refuel_data only.
BASE_CONFIRM_TELECOM = RuleSpec(
    id="GEN-CONFIRM",
    tools=("refuel_data",),
    category="confirmation",
    default_mode="monitor",
    check=require_confirmation,
)
