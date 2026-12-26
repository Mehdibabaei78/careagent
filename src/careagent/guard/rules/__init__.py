"""Rule catalog (Appendix B.1) registered per domain."""

from __future__ import annotations

from careagent.guard.rules.airline import AIRLINE_RULES
from careagent.guard.rules.base import RuleSpec
from careagent.guard.rules.retail import RETAIL_RULES
from careagent.guard.rules.telecom import TELECOM_RULES


def rules_for_domain(domain: str) -> list[RuleSpec]:
    """All rules that apply to one domain."""
    if domain == "airline":
        return [*AIRLINE_RULES, *RETAIL_RULES[:0]]
    if domain == "retail":
        return list(RETAIL_RULES)
    if domain == "telecom":
        return list(TELECOM_RULES)
    return []


__all__ = ["RuleSpec", "rules_for_domain"]
