"""Optional semantic check: one LLM call for conditions no fact can prove (FR-G16).

Default off. The check judges a high-risk write against the policy text. It may
block a given action once per session (the engine enforces that); later the
engine only flags. On any provider error it does not block.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from careagent.core.models import AgentState, Block, LLMReply, LLMRequest, ToolCallProposal

SEMANTIC_PROMPT = (
    "You check one proposed customer-service tool call against the policy. "
    "Answer with exactly one line: 'OK: <short reason>' if the policy allows it, or "
    "'VIOLATION: <short reason>' if a policy condition no structured fact can prove is not met."
)


class SemanticChecker:
    """One-shot policy judge behind the ``guard.semantic_check`` setting."""

    def __init__(
        self,
        *,
        complete: Callable[[LLMRequest], LLMReply],
        model: str,
        policy: str,
    ) -> None:
        self._complete = complete
        self._model = model
        self._policy = policy

    def build_request(self, proposal: ToolCallProposal, state: AgentState) -> LLMRequest:
        content = (
            f"<policy>\n{self._policy}\n</policy>\n"
            f"Proposed action: {proposal.tool} "
            f"{json.dumps(proposal.arguments, ensure_ascii=False, sort_keys=True)}\n"
            f"Thought: {proposal.thought or ''}\nAnswer:"
        )
        return LLMRequest(
            model=self._model,
            system_prompt=SEMANTIC_PROMPT,
            messages=[{"role": "user", "content": content}],
            tools=[],
            tool_choice="auto",
            session_id=state.session_id,
            step=state.step,
        )

    def check(self, proposal: ToolCallProposal, state: AgentState) -> Block | None:
        """Return a Block when the model sees a policy violation, else None."""
        try:
            reply = self._complete(self.build_request(proposal, state))
        except Exception:
            return None
        text = (reply.content or "").strip()
        if text.upper().startswith("VIOLATION"):
            reason = text.split(":", 1)[1].strip() if ":" in text else text
            return Block(
                rule_id="GEN-SEMANTIC",
                reason=f"semantic check found a policy violation: {reason}",
                next=(
                    "Do not perform this action. Explain the policy to the customer or "
                    "offer another option."
                ),
            )
        return None


def action_is_high_risk(tool: str) -> bool:
    """Writes that commonly need a judgment no fact can prove."""
    return tool in {
        "cancel_reservation",
        "update_reservation_flights",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
        "send_payment_request",
        "resume_line",
    }


def semantic_payload(reply: LLMReply) -> dict[str, Any]:
    """Summary recorded in traces for one semantic check reply."""
    return {"content": reply.content, "finish_reason": reply.finish_reason}
