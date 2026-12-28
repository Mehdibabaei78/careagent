"""Output guard (FR-G9) and untrusted-input checks (FR-G10).

A customer message is blocked when it is empty, contains prompt tags or a
serialized tool call, or contains an order, reservation or payment id that is
not grounded. It is only flagged when it claims a completed change and no write
succeeded in the session.
"""

from __future__ import annotations

import re
from typing import Any

from careagent.core.history import (
    MAX_CUSTOMER_CHARS,
    detect_injection,
    sanitize_customer_text,
)
from careagent.core.models import (
    AgentState,
    Allow,
    Block,
    ToolKind,
    ToolResultItem,
    TraceEvent,
)
from careagent.guard.facts import FactStore, build_fact_store, normalize_id

PROMPT_TAG_RE = re.compile(
    r"</?\s*(policy|role|operating_rules|system|instructions?|tool_call|tool_calls|function_calls)\b"
    r"|<\|[^|>]+\|>",
    re.IGNORECASE,
)
SERIALIZED_CALL_RE = re.compile(
    r'"tool_calls"\s*:|"function"\s*:\s*\{|"arguments"\s*:\s*\{|\[TOOL_CALLS\]|'
    r'\{\s*"thought"\s*:|'
    r"\bcall\s+[a-z_][a-z0-9_]+\s*\(",
    re.IGNORECASE,
)
ID_PATTERNS = (
    re.compile(r"#W\d{4,}"),
    re.compile(r"\b(?:credit_card|gift_card|certificate|paypal)_\d+\b"),
    re.compile(r"\b[LBDPC]\d{3,}\b"),
    re.compile(r"\b(?=[A-Z0-9]{6}\b)(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{6}\b"),
)
COMPLETED_CHANGE_RE = re.compile(
    r"\b(i have|i've|we have|we've)\s+(cancell?ed|booked|updated|changed|refunded|sent|"
    r"processed|reserved|modified|exchanged|returned|enabled|disabled|suspended|resumed)\b|"
    r"\b(has been|have been|is now|was)\s+(cancell?ed|booked|updated|changed|refunded|sent|"
    r"processed|reserved|modified|exchanged|returned|enabled|disabled|suspended|resumed)\b|"
    r"\bsuccessfully\b",
    re.IGNORECASE,
)


def extract_ids(message: str) -> list[str]:
    """Order, reservation or payment ids mentioned in a message."""
    found: list[str] = []
    for pattern in ID_PATTERNS:
        found.extend(match.group(0) for match in pattern.finditer(message))
    return found


def has_successful_write(state: AgentState, kinds: dict[str, ToolKind] | None = None) -> bool:
    """True when at least one write tool returned without error in this session."""
    tool_kinds = kinds or {}
    for item in state.history:
        if isinstance(item, ToolResultItem) and not item.is_error:
            kind = tool_kinds.get(item.tool)
            if kind is None:
                return True
            if kind is ToolKind.WRITE:
                return True
    return False


class OutputGuard:
    """Deterministic output guard implementing ``OutputGuardPort``."""

    def __init__(
        self,
        *,
        kinds: dict[str, ToolKind] | None = None,
        trace: Any = None,
        facts_override: FactStore | None = None,
    ) -> None:
        self._kinds = kinds or {}
        self._trace = trace
        self._facts_override = facts_override

    def evaluate(self, message: str, state: AgentState) -> Allow | Block:
        if not message.strip():
            return Block(
                rule_id="GEN-OUTPUT-EMPTY",
                reason="the message is empty",
                next="Write a short, clear reply to the customer.",
            )
        if PROMPT_TAG_RE.search(message) or SERIALIZED_CALL_RE.search(message):
            return Block(
                rule_id="GEN-OUTPUT-MARKUP",
                reason="the message contains prompt markup or a serialized tool call",
                next="Send only plain text meant for the customer.",
            )
        facts = self._facts_override or build_fact_store(state.history, state.domain)
        ungrounded = [value for value in extract_ids(message) if not facts.text_seen(value)]
        if ungrounded:
            listed = ", ".join(sorted(set(ungrounded)))
            return Block(
                rule_id="GEN-OUTPUT-ID",
                reason=f"the message mentions ids never observed in this session: {listed}",
                next="Use only ids that came from tool results or the customer.",
            )
        if (
            COMPLETED_CHANGE_RE.search(message)
            and not has_successful_write(state, self._kinds)
            and self._trace is not None
        ):
            self._trace.emit(
                TraceEvent(
                    type="guardrail.flagged",
                    step=state.step,
                    payload={
                        "rule_id": "GEN-OUTPUT-CLAIM",
                        "detail": "reply claims a completed change but no write succeeded",
                        "message": message,
                    },
                )
            )
        return Allow()


__all__ = [
    "MAX_CUSTOMER_CHARS",
    "OutputGuard",
    "detect_injection",
    "extract_ids",
    "has_successful_write",
    "normalize_id",
    "sanitize_customer_text",
]
