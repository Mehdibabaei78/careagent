"""Benchmark variants, profiles and run configuration (FR-B2, FR-B3, FR-B9).

The four variants share the model, tasks, seeds and user simulator:
``baseline`` is tau-bench's own ``llm_agent``; ``react`` is CareAgent without
guard or HITL; ``react_guard`` adds guardrails; ``full`` adds guardrails and
shadow HITL. The ``official`` profile keeps tau-bench's simulator and judge
defaults; ``dev`` may override them and is stamped ``official: false``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from careagent.bench.report import (
    BenchmarkReport,
    ReportStamps,
    build_report,
    parse_conversations,
    render_html,
    render_markdown,
    trace_counts_for_results,
)
from careagent.config import DOMAINS_DIR, AppConfig, DomainConfig, load_domain_config
from careagent.core.models import ToolKind
from careagent.core.ports import Clock, LLMPort, SystemClock
from careagent.guard.engine import GuardEngine
from careagent.guard.output import OutputGuard
from careagent.hitl.gateway import ApprovalGateway
from careagent.hitl.handoff import FileHandoffStore
from careagent.hitl.risk import RiskPolicy
from careagent.hitl.store import ApprovalStore
from careagent.trace.writer import TraceRecorder

VariantName = Literal["baseline", "react", "react_guard", "full"]
ProfileName = Literal["official", "dev"]
TAU2_COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
ALLOWED_SPLITS = ("train", "test", "base")


@dataclass(frozen=True)
class VariantConfig:
    """What one variant turns on."""

    name: VariantName
    agent: Literal["baseline", "careagent"]
    guard: bool
    hitl_mode: Literal["off", "shadow"]
    description: str

    def snapshot(self) -> dict[str, Any]:
        return {
            "variant": self.name,
            "agent": self.agent,
            "guard": self.guard,
            "hitl_mode": self.hitl_mode,
            "description": self.description,
        }


VARIANTS: dict[str, VariantConfig] = {
    "baseline": VariantConfig(
        name="baseline",
        agent="baseline",
        guard=False,
        hitl_mode="off",
        description="tau-bench llm_agent",
    ),
    "react": VariantConfig(
        name="react",
        agent="careagent",
        guard=False,
        hitl_mode="off",
        description="CareAgent ReAct loop, guard off, HITL off",
    ),
    "react_guard": VariantConfig(
        name="react_guard",
        agent="careagent",
        guard=True,
        hitl_mode="off",
        description="CareAgent ReAct loop with guardrails, HITL off",
    ),
    "full": VariantConfig(
        name="full",
        agent="careagent",
        guard=True,
        hitl_mode="shadow",
        description="CareAgent ReAct loop with guardrails and shadow HITL",
    ),
}


def variant_config(name: str) -> VariantConfig:
    """Return the configuration of one variant or raise ``ValueError``."""
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; choose one of: {', '.join(VARIANTS)}")
    return VARIANTS[name]


@dataclass(frozen=True)
class ProfileSettings:
    """Resolved profile: optional simulator/judge overrides and the official flag."""

    profile: ProfileName
    official: bool
    user_model: str | None
    nl_assertion_model: str | None

    def snapshot(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "official": self.official,
            "user_model": self.user_model,
            "nl_assertion_model": self.nl_assertion_model,
        }


def profile_settings(
    profile: str,
    *,
    user_model: str | None = None,
    nl_assertion_model: str | None = None,
) -> ProfileSettings:
    """Resolve official/dev profile overrides (FR-B9).

    ``official`` always keeps tau-bench defaults and ignores overrides. ``dev``
    may override the user simulator and the NL-assertion judge model, and is
    stamped ``official: false``.
    """
    if profile == "official":
        return ProfileSettings(
            profile="official",
            official=True,
            user_model=None,
            nl_assertion_model=None,
        )
    if profile == "dev":
        return ProfileSettings(
            profile="dev",
            official=False,
            user_model=user_model,
            nl_assertion_model=nl_assertion_model,
        )
    raise ValueError(f"unknown profile {profile!r}; choose one of: official, dev")


def apply_profile(
    settings: ProfileSettings,
    *,
    agent_model: str | None = None,
) -> dict[str, str]:
    """Apply profile overrides and return the resolved model stamp (FR-B7, FR-B9)."""
    from careagent.adapters.tau2.runner import apply_nl_assertion_override, tau2_default_models

    models = tau2_default_models()
    user_model = settings.user_model if settings.user_model is not None else models["user"]
    nl_model = (
        settings.nl_assertion_model
        if settings.nl_assertion_model is not None
        else models["nl_assertions"]
    )
    if settings.profile == "dev" and settings.nl_assertion_model is not None:
        apply_nl_assertion_override(settings.nl_assertion_model)
    return {
        "agent": agent_model if agent_model is not None else models["agent"],
        "user": user_model,
        "nl_assertions": nl_model,
        "communicate": models["communicate"],
    }


def domain_config_hash(domain_config: DomainConfig, app_config: AppConfig) -> str:
    """Stable hash of the application and domain configuration."""
    payload = {
        "app": app_config.model_dump(mode="json"),
        "domain": domain_config.model_dump(mode="json"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def git_commit(repo_root: Path) -> str:
    """Current careagent git commit, or ``unknown`` when unavailable."""
    try:
        done = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    commit = done.stdout.strip()
    return commit if done.returncode == 0 and commit else "unknown"


def build_bench_guard(
    *,
    domain: str,
    domain_config: DomainConfig,
    app_config: AppConfig,
    trace: Any = None,
    complete: Callable[..., Any] | None = None,
    model: str = "",
    policy: str = "",
    clock: Clock | None = None,
) -> GuardEngine:
    """Guard for benchmark runs; rules, limits, grounding and confirmation stay on."""
    return GuardEngine(
        domain=domain,
        domain_config=domain_config,
        tool_specs=[],
        trace=trace,
        limits=app_config.limits,
        clock=clock,
        complete=complete,
        model=model,
        policy=policy,
        semantic_check=app_config.guard.semantic_check == "on",
    )


def build_bench_output_guard(domain_config: DomainConfig) -> OutputGuard:
    """Deterministic output guard using the kinds declared in the domain YAML."""
    kinds = {name: tool.kind for name, tool in domain_config.tools.items()}
    return OutputGuard(kinds=kinds)


def register_variant(
    *,
    variant: VariantConfig,
    domain: str,
    domain_config: DomainConfig,
    app_config: AppConfig,
    llm: LLMPort,
    agent_model: str,
    recorder: TraceRecorder | None,
    created: list[Any],
) -> str:
    """Register one CareAgent variant under a unique name and return the name."""
    from careagent.adapters.tau2.runner import register_agent

    clock = SystemClock()
    guard: Any = None
    output_guard: Any = None
    approvals: Any = None
    approval_policy: Any = None
    store: ApprovalStore | None = None
    handoff: FileHandoffStore | None = None
    if variant.guard:
        guard = build_bench_guard(
            domain=domain,
            domain_config=domain_config,
            app_config=app_config,
            complete=llm.complete,
            model=agent_model,
            clock=clock,
        )
        output_guard = build_bench_output_guard(domain_config)
    if variant.hitl_mode == "shadow":
        store = ApprovalStore(Path(app_config.trace.dir) / "approvals.sqlite3")
        approvals = ApprovalGateway(
            store=store,
            mode="shadow",
            clock=clock,
            timeout_seconds=app_config.hitl.timeout_seconds,
        )
        approval_policy = RiskPolicy(
            domain_config=domain_config,
            threshold_usd=app_config.hitl.threshold_usd,
            domain=domain,
        )
        handoff = FileHandoffStore(
            Path(app_config.trace.dir) / "handoffs",
            tool_kinds={name: tool.kind for name, tool in domain_config.tools.items()},
            clock=clock,
        )
    return register_agent(
        domain,
        llm,
        model=agent_model,
        guard=guard,
        output_guard=output_guard,
        approvals=approvals,
        approval_policy=approval_policy,
        trace=recorder,
        clock=clock,
        domain_config=domain_config,
        react_mode=app_config.react.mode,
        tool_choice=app_config.llm.tool_choice,
        llm_args=app_config.llm.args,
        internal_iterations=app_config.limits.internal_iterations,
        env_errors_before_transfer=app_config.limits.env_errors_before_transfer,
        approval_timeout_seconds=app_config.hitl.timeout_seconds,
        llm_calls_per_session=app_config.limits.llm_calls_per_session,
        minutes_per_session=app_config.limits.minutes_per_session,
        usd_per_session=app_config.limits.usd_per_session,
        handoff=handoff,
        state_store=store,
        created=created,
    )


def load_bench_domain_config(domain: str) -> DomainConfig:
    """Load the domain YAML used by benchmark variants."""
    return load_domain_config(domain, DOMAINS_DIR / f"{domain}.yaml")


def tool_kind_map(domain_config: DomainConfig) -> dict[str, ToolKind]:
    """Kind of every declared tool in a domain."""
    return {name: tool.kind for name, tool in domain_config.tools.items()}


def run_benchmark(
    *,
    domain: str,
    variant_name: str,
    split: str,
    trials: int,
    profile: str,
    config: AppConfig,
    llm: LLMPort,
    agent_model: str,
    seed: int | None = None,
    judge_model: str | None = None,
    user_model: str | None = None,
    run_dir: Path | None = None,
    violation_provider: Callable[[str, Path], Sequence[bool] | None] | None = None,
) -> tuple[BenchmarkReport, Path]:
    """Run one variant through ``tau2.runner.run_domain`` and write its report (FR-B1)."""
    import json

    from careagent.adapters.tau2.runner import close_agents, run_text, text_run_config
    from careagent.trace.writer import TraceRecorder, new_run_id

    variant = variant_config(variant_name)
    settings = profile_settings(profile, user_model=user_model, nl_assertion_model=judge_model)
    models = apply_profile(settings, agent_model=agent_model)
    domain_cfg = load_bench_domain_config(domain)
    target_dir = run_dir if run_dir is not None else Path(config.trace.dir) / new_run_id()
    target_dir.mkdir(parents=True, exist_ok=True)
    save_to = target_dir / "results.json"
    recorder = TraceRecorder(
        runs_dir=target_dir.parent,
        run_id=target_dir.name,
        redact_pii=False,
    )
    created: list[Any] = []
    if variant.agent == "baseline":
        agent_name = "llm_agent"
    else:
        agent_name = register_variant(
            variant=variant,
            domain=domain,
            domain_config=domain_cfg,
            app_config=config,
            llm=llm,
            agent_model=agent_model,
            recorder=recorder,
            created=created,
        )
    kwargs: dict[str, Any] = {
        "domain": domain,
        "task_split_name": split,
        "agent": agent_name,
        "llm_agent": models["agent"],
        "llm_args_agent": dict(config.llm.args),
        "llm_user": models["user"],
        "num_trials": trials,
        "save_to": str(save_to),
        "auto_resume": True,
    }
    if seed is not None:
        kwargs["seed"] = seed
    try:
        run_text(text_run_config(**kwargs))
    finally:
        close_agents(created, reason="benchmark_finished")
        recorder.close()
    stamps = ReportStamps(
        tau2_commit=TAU2_COMMIT,
        git_commit=git_commit(Path.cwd()),
        config_hash=domain_config_hash(domain_cfg, config),
        agent_model=models["agent"],
        user_model=models["user"],
        judge_models=(models["nl_assertions"], models["communicate"]),
        seed=seed,
        trials=trials,
        split=split,
        domain=domain,
        variant=variant_name,
        guard_mode="on" if variant.guard else "off",
        hitl_mode=variant.hitl_mode,
        official=settings.official,
    )
    (target_dir / "stamps.json").write_text(stamps.model_dump_json(indent=2), encoding="utf-8")
    data = json.loads(save_to.read_text(encoding="utf-8"))
    traces_dir = target_dir / "traces"
    trace_counts = trace_counts_for_results(data, traces_dir) if traces_dir.is_dir() else None
    violations: Sequence[bool] | None = None
    if violation_provider is not None:
        violations = violation_provider(domain, save_to)
    conversations = parse_conversations(data, violations=violations, trace_counts=trace_counts)
    report = build_report(
        domain=domain,
        split=split,
        variants={variant_name: conversations},
        stamps={variant_name: stamps},
        trials=trials,
    )
    (target_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    (target_dir / "report.html").write_text(render_html(report), encoding="utf-8")
    return report, target_dir


__all__ = [
    "ALLOWED_SPLITS",
    "TAU2_COMMIT",
    "VARIANTS",
    "ProfileName",
    "ProfileSettings",
    "VariantConfig",
    "VariantName",
    "apply_profile",
    "build_bench_guard",
    "build_bench_output_guard",
    "domain_config_hash",
    "git_commit",
    "load_bench_domain_config",
    "profile_settings",
    "register_variant",
    "run_benchmark",
    "tool_kind_map",
    "variant_config",
]
