"""Approval gateway with the four hitl modes (FR-H2, FR-H4, FR-H6, FR-H7).

Modes: ``prompt`` asks the CLI reviewer inline, ``queue`` stores the request
for later review, ``shadow`` records that approval would be needed and lets
the action proceed, and ``deny`` rejects automatically. Edited arguments run
through the whole guard again; a refused edit raises ``EditRefused`` and the
request stays pending.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, Literal

from careagent.core.errors import CareAgentError
from careagent.core.machine import action_hash
from careagent.core.models import (
    AgentState,
    ApprovalDecided,
    ApprovalDecision,
    ApprovalOutcome,
    ApprovalPending,
    ApprovalRequest,
    ApprovalShadowed,
    Block,
    ConfirmationState,
    Counters,
    FactStoreData,
    NeedEvidence,
    ToolCallProposal,
    Usage,
    canonical_json,
)
from careagent.core.ports import Clock, GuardPort
from careagent.hitl.store import (
    AlreadyDecided,
    ApprovalStore,
    StoredApproval,
    iso,
)

GatewayMode = Literal["prompt", "queue", "shadow", "deny"]
Prompter = Callable[[ApprovalRequest], ApprovalDecision | None]
RefusalHandler = Callable[["EditRefused"], None]


class EditRefused(CareAgentError):
    """The reviewer's edited arguments failed the guard; the request stays pending (FR-H4)."""

    def __init__(self, rule_id: str, reason: str, next_step: str) -> None:
        super().__init__(f"edit refused by rule {rule_id}: {reason}")
        self.rule_id = rule_id
        self.reason = reason
        self.next = next_step


def _empty_state(session_id: str) -> AgentState:
    return AgentState(
        session_id=session_id,
        domain="",
        history=[],
        facts=FactStoreData(),
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )


class ApprovalGateway:
    """Implements ``ApprovalPort`` on top of an ``ApprovalStore``."""

    def __init__(
        self,
        *,
        store: ApprovalStore,
        mode: GatewayMode,
        clock: Clock,
        timeout_seconds: int = 900,
        guard: GuardPort | None = None,
        prompter: Prompter | None = None,
        refusal_handler: RefusalHandler | None = None,
    ) -> None:
        self.store = store
        self.mode: GatewayMode = mode
        self.clock = clock
        self.timeout_seconds = timeout_seconds
        self._guard = guard
        self._prompter = prompter
        self._refusal_handler = refusal_handler

    # -- ApprovalPort --------------------------------------------------------

    def request(self, req: ApprovalRequest) -> ApprovalOutcome:
        """Handle one approval request according to the gateway mode (FR-H2)."""
        if self.mode == "shadow":
            return ApprovalShadowed(approval_id=req.approval_id, would_require=True)
        if self.mode == "deny":
            self.store.request(req)
            decision = ApprovalDecision(
                type="rejected",
                approval_id=req.approval_id,
                reason="hitl.mode=deny rejects automatically",
            )
            return self.decide(req.approval_id, decision, actor="policy")
        self.store.request(req)
        if self.mode == "prompt":
            while True:
                prompted = self._prompter(req) if self._prompter is not None else None
                if prompted is None:
                    return ApprovalPending(approval_id=req.approval_id)
                try:
                    return self.decide(req.approval_id, prompted, actor="cli")
                except EditRefused as exc:
                    if self._refusal_handler is None:
                        raise
                    self._refusal_handler(exc)
        return ApprovalPending(approval_id=req.approval_id)

    def consume(self, approval_id: str, action_hash_value: str) -> None:
        """Consume an approval for exactly one emission of its bound action (FR-H5)."""
        self.store.consume(approval_id, action_hash_value, now=self.clock.now())

    # -- reviewer decisions --------------------------------------------------

    def decide(
        self,
        approval_id: str,
        decision: ApprovalDecision,
        *,
        actor: str,
        now: datetime | None = None,
    ) -> ApprovalDecided:
        """Apply one reviewer decision; edited arguments pass the guard again (FR-H4)."""
        moment = now if now is not None else self.clock.now()
        if decision.type == "expired":
            expired = self.store.expire_overdue(moment, actor=actor)
            for item in expired:
                if item.approval_id == approval_id:
                    return item
            raise AlreadyDecided(f"approval {approval_id!r} cannot be expired before its deadline")
        if decision.type == "edited":
            row = self.store.get(approval_id)
            if row.status != "pending" or iso(moment) >= row.expires_at:
                # Let the store return the expiry or the illegal-transition error.
                return self.store.decide(
                    approval_id, status="rejected", actor=actor, now=moment, reason=decision.reason
                )
            arguments = decision.arguments
            if arguments is None:
                raise EditRefused(
                    "GEN-EDIT",
                    "an edited decision must include replacement arguments",
                    "Send the complete replacement arguments as JSON.",
                )
            if "thought" in arguments:
                raise EditRefused(
                    "GEN-EDIT",
                    "edited arguments must not contain 'thought'",
                    "Remove 'thought' from the replacement arguments.",
                )
            self._validate_edit(row, arguments)
            digest = action_hash(row.session_id, row.tool, arguments)
            return self.store.decide(
                approval_id,
                status="edited",
                actor=actor,
                now=moment,
                reason=decision.reason,
                arguments=dict(arguments),
                action_hash=digest,
            )
        if decision.type == "approved":
            return self.store.decide(
                approval_id, status="approved", actor=actor, now=moment, reason=decision.reason
            )
        return self.store.decide(
            approval_id, status="rejected", actor=actor, now=moment, reason=decision.reason
        )

    def _validate_edit(self, row: StoredApproval, arguments: Mapping[str, Any]) -> None:
        guard = self._guard
        if guard is None:
            return
        stored_state = self.store.load_state(row.session_id)
        state = stored_state if stored_state is not None else _empty_state(row.session_id)
        proposal = ToolCallProposal(
            call_id="edit",
            tool=row.tool,
            arguments=dict(arguments),
            thought=row.request.thought,
        )
        verdict = guard.evaluate(proposal, state)
        if isinstance(verdict, Block):
            raise EditRefused(verdict.rule_id, verdict.reason, verdict.next)
        if isinstance(verdict, NeedEvidence):
            calls = ", ".join(
                f"{call.tool}({canonical_json(call.arguments)})" for call in verdict.calls
            )
            raise EditRefused(
                verdict.rule_id,
                f"the edited action needs more evidence before approval: {calls}",
                "Reject this edit and ask the agent to gather the missing facts first.",
            )
        if stored_state is not None:
            self.store.save_state(state, now=self.clock.now())


__all__ = ["ApprovalGateway", "EditRefused", "GatewayMode", "Prompter", "RefusalHandler"]
