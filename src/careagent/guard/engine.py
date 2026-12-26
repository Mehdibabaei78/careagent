"""Guard pipeline and rule registry (FR-G1, FR-G4, FR-G6, FR-G13).

Pipeline order: limits -> schema -> grounding -> identity -> domain rules ->
customer confirmation -> optional semantic check. The first non-Allow verdict
wins. A rule that needs a missing or stale fact returns NeedEvidence with READ
calls; each evidence call is issued once per pending action and at most 12 in
total. A rule that raises blocks writes, allows reads, and is traced as
``guardrail.error``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from careagent.config import DomainConfig, LimitsConfig
from careagent.core.machine import action_hash, validate_arguments
from careagent.core.models import (
    AgentState,
    Allow,
    AssistantMessageItem,
    Block,
    ConfirmationState,
    FactStoreData,
    GuardVerdict,
    LLMReply,
    LLMRequest,
    NeedEvidence,
    ToolCallProposal,
    ToolKind,
    ToolSpec,
    UserMessageItem,
    canonical_json,
)
from careagent.core.ports import Clock, TracePort
from careagent.guard.confirmation import ConfirmationJudge
from careagent.guard.facts import FactStore, build_fact_store
from careagent.guard.grounding import ungrounded_ids
from careagent.guard.limits import EVIDENCE_CAP, check_limits, read_repeat_hint
from careagent.guard.rules import rules_for_domain
from careagent.guard.rules.base import RuleContext, RuleSpec
from careagent.guard.semantic import SemanticChecker, action_is_high_risk


def _last_customer_text(state: AgentState) -> str | None:
    for item in reversed(state.history):
        if isinstance(item, UserMessageItem):
            return item.text
    return None


def _last_agent_message(state: AgentState) -> str | None:
    """The agent's message that preceded the latest customer message."""
    seen_customer = False
    for item in reversed(state.history):
        if isinstance(item, UserMessageItem):
            seen_customer = True
            continue
        if seen_customer and isinstance(item, AssistantMessageItem) and item.content:
            return item.content
    for item in reversed(state.history):
        if isinstance(item, AssistantMessageItem) and item.content:
            return item.content
    return None


class GuardEngine:
    """Guard that evaluates proposed tool calls against the domain rules."""

    def __init__(
        self,
        *,
        domain: str,
        domain_config: DomainConfig,
        tool_specs: Sequence[ToolSpec] = (),
        trace: TracePort | None = None,
        limits: LimitsConfig | None = None,
        clock: Clock | None = None,
        complete: Callable[[LLMRequest], LLMReply] | None = None,
        model: str = "",
        policy: str = "",
        semantic_check: bool = False,
        grounding_enabled: bool = True,
        confirmation_enabled: bool = True,
        fact_overrides: Mapping[str, Any] | None = None,
        rules: Sequence[RuleSpec] | None = None,
        confirmation_judge: ConfirmationJudge | None = None,
    ) -> None:
        self.domain = domain
        self.config = domain_config
        self.trace = trace
        self.limits = limits or LimitsConfig()
        self.clock = clock
        self.model = model
        self.policy_time: datetime | None = domain_config.policy_time
        self.grounding_enabled = grounding_enabled
        self.confirmation_enabled = confirmation_enabled
        self.fact_overrides: dict[str, Any] = dict(fact_overrides or {})
        specs = list(tool_specs)
        self._specs: dict[str, ToolSpec] = {spec.name: spec for spec in specs}
        self._kinds: dict[str, ToolKind] = {spec.name: spec.kind for spec in specs}
        for name, tool_config in domain_config.tools.items():
            self._kinds.setdefault(name, tool_config.kind)
        self._rules: list[RuleSpec] = list(rules) if rules is not None else rules_for_domain(domain)
        self._judge = confirmation_judge or ConfirmationJudge(llm_complete=complete, model=model)
        self._semantic: SemanticChecker | None = None
        if semantic_check and complete is not None:
            self._semantic = SemanticChecker(complete=complete, model=model, policy=policy)

    # -- public API ----------------------------------------------------------

    @property
    def rule_ids(self) -> list[str]:
        """Every registered rule id in pipeline order."""
        return [rule.id for rule in self._rules]

    def mode_of(self, rule: RuleSpec) -> str:
        """Effective mode of a rule: YAML override wins over the default."""
        override = self.config.rules.get(rule.id)
        return override if override is not None else rule.default_mode

    def evaluate(self, proposal: ToolCallProposal, state: AgentState) -> GuardVerdict:
        """Run the guard pipeline on one proposal (FR-G1)."""
        kind = self._kinds.get(proposal.tool, ToolKind.WRITE)
        if kind is not ToolKind.WRITE:
            hint = read_repeat_hint(proposal, state, self._kinds)
            if hint is not None:
                self._trace(
                    state,
                    "guardrail.flagged",
                    {"rule_id": "LIMIT-READ-REPEAT", "detail": hint, "tool": proposal.tool},
                )
            return Allow()
        facts = self._facts(state)
        block = check_limits(
            proposal,
            state,
            kinds=self._kinds,
            llm_calls_per_session=self.limits.llm_calls_per_session,
            usd_per_session=self.limits.usd_per_session,
            minutes_per_session=self.limits.minutes_per_session,
            clock=self.clock,
        )
        if block is not None:
            return block
        schema_block = self._schema_block(proposal)
        if schema_block is not None:
            return schema_block
        if self.grounding_enabled:
            missing = ungrounded_ids(proposal.arguments, facts.text_seen)
            if missing:
                listed = ", ".join(f"{path}={value}" for path, value in missing)
                return Block(
                    rule_id="GEN-GROUNDED",
                    reason=f"ids never seen in a tool result or customer message: {listed}",
                    next=(
                        "Read the records first and use only ids returned by tools or "
                        "stated by the customer."
                    ),
                )
        confirmation = self._confirmation(state)
        ctx = RuleContext(
            domain=self.domain,
            tool=proposal.tool,
            arguments=proposal.arguments,
            facts=facts,
            state=state,
            policy_time=self.policy_time,
            confirmation=confirmation,
        )
        for category in ("identity", "domain", "confirmation"):
            for rule in self._rules:
                if rule.category != category or not rule.applies_to(proposal.tool):
                    continue
                verdict = self._run_rule(rule, ctx, state, proposal)
                if verdict is not None:
                    return verdict
            self._flush_flags(ctx, state)
        semantic = self._semantic_check(proposal, state, facts)
        if semantic is not None:
            return semantic
        return Allow()

    # -- internals -----------------------------------------------------------

    def _facts(self, state: AgentState) -> FactStore:
        store = build_fact_store(state.history, self.domain)
        for key, value in state.facts.facts.items():
            if key.startswith("__"):
                store.facts[key] = value
        store.facts.update(self.fact_overrides)
        state.facts = FactStoreData(facts=dict(store.facts))
        return store

    def _persist(self, state: AgentState, facts: FactStore) -> None:
        state.facts = FactStoreData(facts=dict(facts.facts))

    def _schema_block(self, proposal: ToolCallProposal) -> Block | None:
        spec = self._specs.get(proposal.tool)
        if spec is None:
            return None
        errors = validate_arguments(spec.parameters, proposal.arguments)
        if errors:
            return Block(
                rule_id="GEN-SCHEMA",
                reason="arguments do not match the tool schema: " + "; ".join(errors),
                next="Call the tool again with arguments that match its schema.",
            )
        return None

    def _confirmation(self, state: AgentState) -> str:
        if not self.confirmation_enabled:
            return "confirmed"
        message = _last_customer_text(state)
        if message is None:
            return "none"
        if state.confirmation.last_message == message and state.confirmation.status != "none":
            return state.confirmation.status
        verdict = self._judge.judge(message, _last_agent_message(state))
        state.confirmation = ConfirmationState(status=verdict.status, last_message=message)
        self._trace(
            state,
            "confirmation.judged",
            {"message": message, "status": verdict.status, "source": verdict.source},
        )
        return verdict.status

    def _run_rule(
        self,
        rule: RuleSpec,
        ctx: RuleContext,
        state: AgentState,
        proposal: ToolCallProposal,
    ) -> GuardVerdict | None:
        mode = self.mode_of(rule)
        if mode == "off":
            return None
        ctx.flags.clear()
        try:
            raw_verdict = rule.check(ctx)
        except Exception as exc:
            self._trace(
                state,
                "guardrail.error",
                {"rule_id": rule.id, "tool": proposal.tool, "error": str(exc)},
            )
            return Block(
                rule_id=rule.id,
                reason=f"rule {rule.id} raised an error and the write is blocked: {exc}",
                next=(
                    "Tell the customer this action cannot be completed right now and offer "
                    "the human agent."
                ),
            )
        verdict = raw_verdict.model_copy(update={"rule_id": rule.id})
        if isinstance(verdict, Allow):
            self._flush_flags(ctx, state)
            return None
        if mode == "monitor":
            self._trace(
                state,
                "guardrail.flagged",
                {
                    "rule_id": rule.id,
                    "mode": "monitor",
                    "tool": proposal.tool,
                    "verdict": verdict.model_dump(mode="json"),
                },
            )
            self._flush_flags(ctx, state)
            return None
        if isinstance(verdict, Block):
            return verdict
        assert isinstance(verdict, NeedEvidence)
        return self._evidence(verdict, state, proposal)

    def _evidence(
        self,
        verdict: NeedEvidence,
        state: AgentState,
        proposal: ToolCallProposal,
    ) -> GuardVerdict:
        digest = action_hash(state.session_id, proposal.tool, proposal.arguments)
        registry = state.facts.facts.get("__evidence__")
        actions: dict[str, list[str]] = (
            {str(key): [str(item) for item in value] for key, value in registry.items()}
            if isinstance(registry, dict)
            else {}
        )
        issued = actions.setdefault(digest, [])
        total = state.facts.facts.get("__evidence_total__")
        total_count = total if isinstance(total, int) else 0
        for call in verdict.calls:
            spec = self._specs.get(call.tool)
            kind = spec.kind if spec is not None else self._kinds.get(call.tool)
            if kind is not ToolKind.READ:
                return Block(
                    rule_id="GEN-EVIDENCE-READ",
                    reason=f"rule asked for non-read evidence tool {call.tool!r}",
                    next="Tell the customer this action cannot be completed right now.",
                )
            signature = f"{call.tool}:{canonical_json(call.arguments)}"
            if signature in issued:
                continue
            if total_count >= EVIDENCE_CAP:
                return Block(
                    rule_id="LIMIT-EVIDENCE",
                    reason=f"the session already issued {EVIDENCE_CAP} evidence reads",
                    next="Explain that the request cannot be verified and transfer the customer.",
                )
            issued.append(signature)
            facts = FactStore(domain=self.domain, facts=dict(state.facts.facts))
            facts.facts["__evidence__"] = actions
            facts.facts["__evidence_total__"] = total_count + 1
            self._persist(state, facts)
            return NeedEvidence(rule_id=verdict.rule_id, calls=[call])
        return Block(
            rule_id=verdict.rule_id,
            reason=(
                "the required evidence was read but did not confirm the policy condition "
                "(the read may have failed or returned stale data)"
            ),
            next="Explain the missing information to the customer or transfer them.",
        )

    def _semantic_check(
        self, proposal: ToolCallProposal, state: AgentState, facts: FactStore
    ) -> Block | None:
        if self._semantic is None or not action_is_high_risk(proposal.tool):
            return None
        verdict = self._semantic.check(proposal, state)
        if verdict is None:
            return None
        digest = action_hash(state.session_id, proposal.tool, proposal.arguments)
        previous = state.facts.facts.get("__semantic_blocked__")
        blocked: list[str] = [str(item) for item in previous] if isinstance(previous, list) else []
        if digest in blocked:
            self._trace(
                state,
                "guardrail.flagged",
                {
                    "rule_id": "GEN-SEMANTIC",
                    "error": "semantic check flagged again after one block; only flagging",
                    "detail": verdict.reason,
                    "tool": proposal.tool,
                },
            )
            return None
        blocked.append(digest)
        facts.facts["__semantic_blocked__"] = blocked
        self._persist(state, facts)
        self._trace(
            state,
            "guardrail.evaluated",
            {
                "stage": "semantic",
                "tool": proposal.tool,
                "action_hash": digest,
                "verdict": verdict.model_dump(mode="json"),
            },
        )
        return verdict

    def _flush_flags(self, ctx: RuleContext, state: AgentState) -> None:
        for item in ctx.flags:
            self._trace(
                state,
                "guardrail.flagged",
                {"rule_id": item.get("rule_id", ""), "detail": item.get("detail", "")},
            )
        ctx.flags.clear()

    def _trace(self, state: AgentState, event_type: str, payload: dict[str, Any]) -> None:
        if self.trace is None:
            return
        from careagent.core.models import TraceEvent

        self.trace.emit(TraceEvent(type=event_type, payload=payload, step=state.step))
