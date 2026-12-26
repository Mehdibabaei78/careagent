"""Customer confirmation verdicts (FR-G7, Appendix B.3).

``YES`` alone confirms, ``NO`` alone denies, and a mixed or missing signal is
ambiguous: one cheap LLM call may judge it, cached per message. Offline or on
error the verdict is "not confirmed".
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from careagent.core.models import LLMReply, LLMRequest

ConfirmationStatus = Literal["confirmed", "denied", "unclear"]

YES = re.compile(
    r"\b(yes|yeah|yep|yup|sure|ok|okay|correct|confirm(ed|s)?|proceed|go ahead|please do|"
    r"that'?s right|right|sounds good|perfect|absolutely|definitely|of course|do it|fine|"
    r"great|works|agree)\b",
    re.IGNORECASE,
)
NO = re.compile(
    r"\b(no|not|don'?t|do not|wait|hold on|stop|instead|actually|never ?mind|cancel that)\b",
    re.IGNORECASE,
)

_JUDGE_PROMPT = (
    "You decide whether a customer reply affirms the agent's previous message. "
    "Answer with exactly one word: YES or NO."
)


@dataclass(frozen=True)
class ConfirmationVerdict:
    """One judged customer message."""

    status: ConfirmationStatus
    message: str
    source: Literal["pattern", "llm", "fallback"]


def pattern_verdict(message: str) -> ConfirmationStatus:
    """Pattern rule of Appendix B.3: YES without NO confirms, NO without YES denies."""
    has_yes = YES.search(message) is not None
    has_no = NO.search(message) is not None
    if has_yes and not has_no:
        return "confirmed"
    if has_no and not has_yes:
        return "denied"
    return "unclear"


def build_judge_prompt(agent_message: str | None, customer_message: str) -> str:
    """Prompt text for the ambiguous case."""
    return (
        f"{_JUDGE_PROMPT}\n"
        f"Agent: {agent_message or '(none)'}\n"
        f"Customer: {customer_message}\n"
        "Answer:"
    )


class ConfirmationJudge:
    """Pattern check with a cached optional LLM fallback for ambiguous replies."""

    def __init__(
        self,
        *,
        llm_complete: Callable[[LLMRequest], LLMReply] | None = None,
        model: str = "",
        session_id: str = "",
    ) -> None:
        self._complete = llm_complete
        self._model = model
        self._session_id = session_id
        self._cache: dict[str, ConfirmationStatus] = {}

    def judge(self, customer_message: str, agent_message: str | None) -> ConfirmationVerdict:
        status = pattern_verdict(customer_message)
        if status != "unclear":
            return ConfirmationVerdict(status=status, message=customer_message, source="pattern")
        cache_key = f"{self._session_id}|{customer_message}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return ConfirmationVerdict(status=cached, message=customer_message, source="llm")
        if self._complete is None:
            return ConfirmationVerdict(
                status="unclear", message=customer_message, source="fallback"
            )
        request = LLMRequest(
            model=self._model,
            system_prompt=_JUDGE_PROMPT,
            messages=[
                {"role": "user", "content": build_judge_prompt(agent_message, customer_message)}
            ],
            tools=[],
            tool_choice="auto",
            session_id=self._session_id,
            step=0,
        )
        try:
            reply = self._complete(request)
        except Exception:
            return ConfirmationVerdict(
                status="unclear", message=customer_message, source="fallback"
            )
        text = (reply.content or "").strip().lower()
        status = (
            "confirmed"
            if text.startswith("yes")
            else "denied"
            if text.startswith("no")
            else "unclear"
        )
        self._cache[cache_key] = status
        return ConfirmationVerdict(status=status, message=customer_message, source="llm")
