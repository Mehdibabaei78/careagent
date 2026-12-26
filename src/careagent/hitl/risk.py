"""Approval policy from the domain YAML plus facts-based risk (FR-H1).

Each write tool is ``never``, ``always`` or ``over_threshold``. An unknown
amount counts as over the threshold, and a write tool missing from the YAML
counts as ``always``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from careagent.config import DomainConfig
from careagent.core.models import AgentState, ToolCallProposal, ToolKind
from careagent.guard.facts import FactStore, build_fact_store
from careagent.hitl.impact import ImpactEstimator


def _id_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for nested in value.values():
            yield from _id_values(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _id_values(nested)


class RiskPolicy:
    """Decide whether a guard-allowed write needs supervisor approval."""

    def __init__(
        self,
        *,
        domain_config: DomainConfig,
        threshold_usd: float = 500.0,
        estimator: ImpactEstimator | None = None,
        domain: str | None = None,
    ) -> None:
        self.config = domain_config
        self.threshold_usd = threshold_usd
        self.estimator = estimator if estimator is not None else ImpactEstimator()
        self.domain = domain if domain is not None else domain_config.domain

    def approval_mode(self, tool: str) -> str:
        """Approval mode of a tool: ``always`` when the YAML omits it."""
        tool_config = self.config.tools.get(tool)
        if tool_config is None or tool_config.approval is None:
            return "always"
        return tool_config.approval

    def _facts(self, state: AgentState) -> FactStore:
        store = build_fact_store(state.history, self.domain)
        for key, value in state.facts.facts.items():
            if key.startswith("__"):
                store.facts[key] = value
        return store

    def amount(self, proposal: ToolCallProposal, state: AgentState) -> float | None:
        """Amount at stake for this proposal, or ``None`` when unknown."""
        return self.estimator.estimate(proposal.tool, proposal.arguments, self._facts(state))

    def required(self, proposal: ToolCallProposal, state: AgentState) -> bool:
        """True when this proposal needs supervisor approval before emission."""
        if self.config.tool_kind(proposal.tool) is not ToolKind.WRITE:
            return False
        mode = self.approval_mode(proposal.tool)
        if mode == "never":
            return False
        if mode == "always":
            return True
        amount = self.amount(proposal, state)
        if amount is None:
            return True
        return amount > self.threshold_usd

    def describe(self, proposal: ToolCallProposal, state: AgentState) -> dict[str, Any]:
        """Enrich an approval request with amount, risk reason and facts used."""
        mode = self.approval_mode(proposal.tool)
        amount = self.amount(proposal, state)
        if mode == "always":
            reason = f"{proposal.tool} always requires supervisor approval"
        elif mode == "over_threshold":
            if amount is None:
                reason = (
                    f"{proposal.tool} amount is unknown, which counts as over the "
                    f"${self.threshold_usd:.2f} threshold"
                )
            else:
                reason = (
                    f"{proposal.tool} amount ${amount:.2f} is over the "
                    f"${self.threshold_usd:.2f} threshold"
                )
        else:
            reason = f"{proposal.tool} does not require approval"
        return {
            "amount_usd": amount,
            "risk_reason": reason,
            "facts_used": self._facts_used(proposal, state),
        }

    def _facts_used(self, proposal: ToolCallProposal, state: AgentState) -> dict[str, Any]:
        """Facts that identify the entities touched by this action."""
        facts = self._facts(state)
        wanted = set(_id_values(proposal.arguments))
        used: dict[str, Any] = {}
        for table_name in (
            "reservations",
            "orders",
            "bills",
            "lines",
            "plans",
            "users",
            "customers",
            "items",
        ):
            for key, value in facts.table(table_name).items():
                if key in wanted and isinstance(value, dict):
                    used[f"{table_name}.{key}"] = value
        return used


__all__ = ["RiskPolicy"]
