"""Builders that wire the guardrail layers into drivers (chat, bench, console)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from careagent.config import AppConfig, DomainConfig
from careagent.core.models import LLMReply, LLMRequest, ToolSpec
from careagent.core.ports import Clock, TracePort
from careagent.guard.engine import GuardEngine
from careagent.guard.output import OutputGuard
from careagent.hitl.risk import RiskPolicy


def tool_kinds(specs: Sequence[ToolSpec]) -> dict[str, Any]:
    """Map every tool name to its declared kind."""
    return {spec.name: spec.kind for spec in specs}


def build_guard(
    *,
    domain: str,
    domain_config: DomainConfig,
    tool_specs: Sequence[ToolSpec],
    app_config: AppConfig,
    trace: TracePort | None = None,
    complete: Callable[[LLMRequest], LLMReply] | None = None,
    model: str = "",
    policy: str = "",
    clock: Clock | None = None,
    fact_overrides: Mapping[str, Any] | None = None,
) -> GuardEngine:
    """Build the layered guard: limits, grounding, rules, confirmation, semantic."""
    return GuardEngine(
        domain=domain,
        domain_config=domain_config,
        tool_specs=tool_specs,
        trace=trace,
        limits=app_config.limits,
        clock=clock,
        complete=complete,
        model=model,
        policy=policy,
        semantic_check=app_config.guard.semantic_check == "on",
        fact_overrides=fact_overrides,
    )


def build_output_guard(
    tool_specs: Sequence[ToolSpec], *, trace: TracePort | None = None
) -> OutputGuard:
    """Build the deterministic output guard for one domain."""
    return OutputGuard(kinds=tool_kinds(tool_specs), trace=trace)


def build_risk_policy(domain_config: DomainConfig, app_config: AppConfig) -> RiskPolicy:
    """Build the approval policy from the domain YAML and the threshold."""
    return RiskPolicy(
        domain_config=domain_config,
        threshold_usd=app_config.hitl.threshold_usd,
        domain=domain_config.domain,
    )
