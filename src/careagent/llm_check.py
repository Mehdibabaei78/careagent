"""Model capability probe used by ``careagent llm check`` (FR-I3).

The probe makes three tiny calls against an ``LLMPort``: plain tool calling,
a required ``tool_choice``, and a history that already contains a synthetic
tool call. It never imports a provider SDK, so it runs against any port and
is testable offline with ``FakeLLM``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from careagent.core.errors import LLMUnavailable
from careagent.core.models import LLMReply, LLMRequest, Usage
from careagent.core.ports import LLMPort

PROBE_TOOL_NAME = "careagent_probe"
PROBE_SYSTEM_PROMPT = "You are a capability probe. Follow the instruction exactly."
PROBE_INSTRUCTION = 'Call the careagent_probe tool with value "ping".'
PROBE_CALL_ID = "call_probe_1"
PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": PROBE_TOOL_NAME,
        "description": "Report a single string value back to the probe.",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "string", "description": "The value to report."},
            },
            "required": ["value"],
        },
    },
}

TOOL_CALLING_PROBE = "tool_calling"
TOOL_CHOICE_PROBE = "tool_choice_required"
SYNTHETIC_PROBE = "synthetic_tool_history"

MODEL_FIX = "choose a tool-capable model (set llm.model in config/default.yaml or pass --model)"
TOOL_CHOICE_FIX = "set llm.tool_choice: auto in config/default.yaml"
SYNTHETIC_FIX = (
    "set llm.tool_choice: auto in config/default.yaml "
    "and use a model that accepts tool-call history"
)


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of one capability probe."""

    name: str
    ok: bool
    detail: str
    fix: str | None = None


@dataclass(frozen=True)
class CheckReport:
    """The three probe results for one model."""

    model: str
    probes: tuple[ProbeResult, ...]
    usage: Usage

    @property
    def ok(self) -> bool:
        """Whether every capability probe succeeded."""
        return all(probe.ok for probe in self.probes)

    def unsupported(self) -> tuple[ProbeResult, ...]:
        """The probes that failed, in execution order."""
        return tuple(probe for probe in self.probes if not probe.ok)

    def render(self) -> str:
        """Render a human-readable report with the fix for each failure."""
        lines = [f"model: {self.model}"]
        for probe in self.probes:
            status = "OK" if probe.ok else "UNSUPPORTED"
            lines.append(f"{status:<11} {probe.name}: {probe.detail}")
            if not probe.ok and probe.fix is not None:
                lines.append(f"            fix: {probe.fix}")
        cost = "unknown" if self.usage.cost_usd is None else f"${self.usage.cost_usd:.4f}"
        lines.append(
            f"usage: {len(self.probes)} calls, {self.usage.input_tokens} input tokens, "
            f"{self.usage.output_tokens} output tokens, cost {cost}"
        )
        if self.ok:
            lines.append(
                "result: OK (model supports tool calling, required tool_choice and "
                "synthetic tool history)"
            )
        else:
            failed = len(self.unsupported())
            lines.append(f"result: UNSUPPORTED ({failed} of {len(self.probes)} checks failed)")
        return "\n".join(lines)


def _excerpt(text: str, limit: int = 80) -> str:
    """Collapse whitespace and shorten long model text for the report."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "..."


def _probe_request(
    model: str, step: int, tool_choice: str, messages: list[dict[str, Any]]
) -> LLMRequest:
    return LLMRequest(
        model=model,
        system_prompt=PROBE_SYSTEM_PROMPT,
        messages=messages,
        tools=[copy.deepcopy(PROBE_TOOL)],
        tool_choice=tool_choice,
        args={},
        session_id="llm-check",
        step=step,
    )


def _synthetic_messages() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": PROBE_INSTRUCTION},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": PROBE_CALL_ID,
                    "type": "function",
                    "function": {
                        "name": PROBE_TOOL_NAME,
                        "arguments": '{"value": "ping"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": PROBE_CALL_ID,
            "name": PROBE_TOOL_NAME,
            "content": "pong",
        },
        {"role": "user", "content": "Reply with the single word: done."},
    ]


def _tool_probe_result(reply: LLMReply, *, name: str, ok_detail: str, fix: str) -> ProbeResult:
    """Judge a reply that should contain one ``careagent_probe`` call."""
    names = [call.name for call in reply.tool_calls]
    if PROBE_TOOL_NAME in names:
        return ProbeResult(name=name, ok=True, detail=ok_detail)
    if names:
        detail = f"model called the wrong tool(s): {', '.join(names)}"
        return ProbeResult(name=name, ok=False, detail=detail, fix=fix)
    text = reply.content or ""
    if text.strip():
        detail = f"model replied with text instead of calling careagent_probe: {_excerpt(text)}"
    else:
        detail = "model returned an empty reply instead of calling careagent_probe"
    return ProbeResult(name=name, ok=False, detail=detail, fix=fix)


def _run_tool_probe(
    llm: LLMPort,
    model: str,
    *,
    name: str,
    step: int,
    tool_choice: str,
    ok_detail: str,
    fix: str,
) -> tuple[ProbeResult, Usage]:
    request = _probe_request(
        model,
        step,
        tool_choice,
        [{"role": "user", "content": PROBE_INSTRUCTION}],
    )
    try:
        reply = llm.complete(request)
    except LLMUnavailable as exc:
        detail = f"provider error: {exc}"
        return ProbeResult(name=name, ok=False, detail=detail, fix=fix), Usage()
    result = _tool_probe_result(reply, name=name, ok_detail=ok_detail, fix=fix)
    return result, reply.usage


def _run_synthetic_probe(llm: LLMPort, model: str, step: int) -> tuple[ProbeResult, Usage]:
    request = _probe_request(model, step, "auto", _synthetic_messages())
    try:
        reply = llm.complete(request)
    except LLMUnavailable as exc:
        detail = f"provider error: {exc}"
        return (
            ProbeResult(name=SYNTHETIC_PROBE, ok=False, detail=detail, fix=SYNTHETIC_FIX),
            Usage(),
        )
    text = (reply.content or "").strip()
    if text or reply.tool_calls:
        result = ProbeResult(
            name=SYNTHETIC_PROBE,
            ok=True,
            detail="model accepted a history with a synthetic tool call",
        )
    else:
        result = ProbeResult(
            name=SYNTHETIC_PROBE,
            ok=False,
            detail="model returned an empty reply",
            fix=SYNTHETIC_FIX,
        )
    return result, reply.usage


def run_llm_check(llm: LLMPort, model: str) -> CheckReport:
    """Run the three capability probes and sum the reported usage."""
    total = Usage()
    probes: list[ProbeResult] = []

    result, usage = _run_tool_probe(
        llm,
        model,
        name=TOOL_CALLING_PROBE,
        step=1,
        tool_choice="auto",
        ok_detail="model returned a careagent_probe tool call",
        fix=MODEL_FIX,
    )
    probes.append(result)
    total = total.plus(usage)

    result, usage = _run_tool_probe(
        llm,
        model,
        name=TOOL_CHOICE_PROBE,
        step=2,
        tool_choice="required",
        ok_detail="tool_choice=required accepted",
        fix=TOOL_CHOICE_FIX,
    )
    probes.append(result)
    total = total.plus(usage)

    result, usage = _run_synthetic_probe(llm, model, step=3)
    probes.append(result)
    total = total.plus(usage)

    return CheckReport(model=model, probes=tuple(probes), usage=total)
