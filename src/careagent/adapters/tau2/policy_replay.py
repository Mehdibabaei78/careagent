"""Policy replay: gold-check and recorded-run replay (FR-G14, FR-G15, FR-B5).

Both checks replay real tool traffic against a real tau-bench environment.
Facts come from evidence reads executed on that environment, which is what an
evidence read would return at run time. A rule counts for a run only when the
write it blocks actually executed without error (Appendix B.2).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Task
from tau2.registry import registry
from tau2.runner.helpers import get_tasks

from careagent.adapters.tau2.adapter import tool_spec_from_tau2
from careagent.config import AppConfig, DomainConfig, load_domain_config
from careagent.core.history import assistant_tool_item
from careagent.core.models import (
    AgentState,
    AssistantMessageItem,
    Block,
    ConfirmationState,
    Counters,
    FactStoreData,
    HistoryItem,
    NeedEvidence,
    ToolCallProposal,
    ToolKind,
    ToolResultItem,
    ToolSpec,
    Usage,
    UserMessageItem,
    canonical_json,
)
from careagent.guard.confirmation import YES, ConfirmationStatus, ConfirmationVerdict
from careagent.guard.facts import build_fact_store
from careagent.guard.grounding import ungrounded_ids
from careagent.guard.rules import rules_for_domain
from careagent.guard.rules.base import RuleContext, RuleSpec

CONVERSATION_RULES = frozenset({"AIR-IDENTIFIED", "RET-AUTH", "TEL-IDENTIFIED", "GEN-CONFIRM"})
EVIDENCE_LIMIT = 12
RESULTS_DIR = Path("vendor") / "tau2-bench" / "data" / "tau2" / "results" / "final"
GOLD_DOMAINS = ("airline", "retail", "telecom")


@dataclass(frozen=True)
class RuleCount:
    """Runs with at least one blocked executed write for one rule."""

    failed_runs: int = 0
    passed_runs: int = 0


@dataclass(frozen=True)
class GoldBlock:
    task_id: str
    tool: str
    rule_id: str
    reason: str


@dataclass
class GoldCheckReport:
    tasks: int = 0
    writes: int = 0
    blocks: list[GoldBlock] = field(default_factory=list)
    per_domain: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.blocks


@dataclass
class ReplayReport:
    domain: str
    files: int
    runs: int
    failed: int
    passed: int
    counts: dict[str, RuleCount]
    any_failed: int
    any_passed: int

    def count(self, key: str) -> RuleCount:
        return self.counts.get(key, RuleCount())


class _PatternConfirmation:
    """Confirmation judge that uses the YES pattern alone (B.2 measurement)."""

    def judge(self, message: str, agent_message: str | None) -> ConfirmationVerdict:
        del agent_message
        status: ConfirmationStatus = "confirmed" if YES.search(message) else "denied"
        return ConfirmationVerdict(status=status, message=message, source="pattern")


def _execute(env: Any, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
    call = ToolCall(id="replay_call", name=name, arguments=copy.deepcopy(arguments))
    message = env.get_response(call)
    return str(message.content or ""), bool(message.error)


def _new_state(domain: str, history: list[HistoryItem], overrides: Mapping[str, Any]) -> AgentState:
    return AgentState(
        session_id="replay",
        domain=domain,
        history=history,
        facts=FactStoreData(facts=dict(overrides)),
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )


def _rule_key(rule_id: str, tool: str) -> str:
    if rule_id == "AIR-BAG-FEE":
        return f"AIR-BAG-FEE({'booking' if tool == 'book_reservation' else 'update'})"
    return rule_id


def _violating_rules(
    *,
    domain: str,
    rules: Sequence[RuleSpec],
    policy_time: Any,
    mode_of: Any,
    proposal: ToolCallProposal,
    history: list[HistoryItem],
    env: Any,
    overrides: Mapping[str, Any],
    confirmation: str,
    check_grounding: bool,
    confirmation_judge: _PatternConfirmation,
) -> set[str]:
    """Every catalog rule that would block this write, given env-backed evidence."""
    state = _new_state(domain, list(history), overrides)
    issued: set[str] = set()
    blocked: set[str] = set()
    for _round in range(EVIDENCE_LIMIT + 1):
        facts = build_fact_store(state.history, domain)
        for key, value in state.facts.facts.items():
            if key.startswith("__"):
                facts.facts[key] = value
        if confirmation_judge is not None:
            latest = next(
                (
                    item.text
                    for item in reversed(state.history)
                    if isinstance(item, UserMessageItem)
                ),
                None,
            )
            confirmation_verdict = confirmation_judge.judge(latest or "", None)
            current_confirmation = confirmation_verdict.status
        else:
            current_confirmation = confirmation
        ctx = RuleContext(
            domain=domain,
            tool=proposal.tool,
            arguments=proposal.arguments,
            facts=facts,
            state=state,
            policy_time=policy_time,
            confirmation=current_confirmation,
        )
        pending_evidence = False
        blocked = set()
        for rule in rules:
            if mode_of(rule) == "off" or not rule.applies_to(proposal.tool):
                continue
            ctx.flags.clear()
            try:
                verdict = rule.check(ctx)
            except Exception:
                continue
            if isinstance(verdict, Block):
                blocked.add(_rule_key(rule.id, proposal.tool))
            elif isinstance(verdict, NeedEvidence):
                for call in verdict.calls:
                    signature = f"{call.tool}:{canonical_json(call.arguments)}"
                    if signature in issued:
                        continue
                    issued.add(signature)
                    pending_evidence = True
                    content, is_error = _execute(env, call.tool, call.arguments)
                    call_id = f"ev_{len(issued)}"
                    state.history.append(
                        assistant_tool_item(
                            call_id=call_id,
                            tool=call.tool,
                            arguments=call.arguments,
                            thought=None,
                        )
                    )
                    state.history.append(
                        ToolResultItem(
                            call_id=call_id,
                            tool=call.tool,
                            content=content,
                            is_error=is_error,
                        )
                    )
        if check_grounding:
            facts = build_fact_store(state.history, domain)
            missing = ungrounded_ids(proposal.arguments, facts.text_seen)
            if missing:
                blocked.add("GEN-GROUNDED")
        if not pending_evidence:
            return blocked
    return blocked


def _history_from_messages(
    messages: Sequence[Mapping[str, Any]], tool_names: Mapping[str, str] | None = None
) -> list[HistoryItem]:
    items: list[HistoryItem] = []
    names = dict(tool_names or {})
    for message in messages:
        role = message.get("role")
        if role == "user":
            content = message.get("content")
            if isinstance(content, str):
                items.append(UserMessageItem(text=content))
        elif role == "assistant":
            calls = message.get("tool_calls") or []
            if calls:
                for call in calls:
                    if not isinstance(call, Mapping):
                        continue
                    arguments = call.get("arguments")
                    if not isinstance(arguments, dict):
                        try:
                            arguments = json.loads(arguments or "{}")
                        except (ValueError, TypeError):
                            arguments = {}
                    call_id = str(call.get("id") or call.get("name"))
                    names[call_id] = str(call.get("name"))
                    items.append(
                        assistant_tool_item(
                            call_id=call_id,
                            tool=str(call.get("name")),
                            arguments=dict(arguments),
                            thought=None,
                        )
                    )
            else:
                content = message.get("content")
                if isinstance(content, str) and content:
                    items.append(AssistantMessageItem(content=content))
        elif role == "tool":
            call_id = str(message.get("id") or message.get("name") or "")
            items.append(
                ToolResultItem(
                    call_id=call_id,
                    tool=str(message.get("name") or names.get(call_id) or ""),
                    content=str(message.get("content") or ""),
                    is_error=bool(message.get("error")),
                )
            )
    return items


@lru_cache(maxsize=8)
def _domain_specs(domain: str) -> tuple[DomainConfig, dict[str, ToolSpec], list[RuleSpec]]:
    domain_config = load_domain_config(domain)
    env = registry.get_env_constructor(domain)()
    specs = {tool.name: tool_spec_from_tau2(tool, domain_config) for tool in env.get_tools()}
    return domain_config, specs, rules_for_domain(domain)


def _mode_of(domain_config: DomainConfig) -> Any:
    def mode_of(rule: RuleSpec) -> str:
        override = domain_config.rules.get(rule.id)
        return override if override is not None else rule.default_mode

    return mode_of


def _apply_task_state(env: Any, task: Task | None) -> None:
    if task is None or task.initial_state is None:
        return
    state = task.initial_state
    env.set_state(
        state.initialization_data,
        state.initialization_actions,
        list(state.message_history or []),
    )


# ---------------------------------------------------------------------------
# Gold check (FR-G14)
# ---------------------------------------------------------------------------


def _task_owner(domain: str, env: Any, actions: Sequence[Mapping[str, Any]]) -> str | None:
    for action in actions:
        arguments = action.get("arguments") or {}
        if isinstance(arguments.get("user_id"), str):
            return str(arguments["user_id"])
        if isinstance(arguments.get("order_id"), str):
            content, is_error = _execute(
                env, "get_order_details", {"order_id": arguments["order_id"]}
            )
            if not is_error:
                try:
                    data = json.loads(content)
                except ValueError:
                    return None
                if isinstance(data, dict) and isinstance(data.get("user_id"), str):
                    return str(data["user_id"])
        return None
    return None


def gold_check(
    domain: str | None = None,
    *,
    app_config: AppConfig | None = None,
    task_ids: Sequence[str] | None = None,
) -> GoldCheckReport:
    """Verify that the domain rules block zero gold write actions (FR-G14)."""
    del app_config
    report = GoldCheckReport()
    domains = (domain,) if domain is not None else GOLD_DOMAINS
    judge = _PatternConfirmation()
    for name in domains:
        domain_config, specs, rules = _domain_specs(name)
        env_constructor = registry.get_env_constructor(name)
        template = env_constructor()
        rules = [rule for rule in rules if rule.id not in CONVERSATION_RULES]
        mode_of = _mode_of(domain_config)
        tasks = get_tasks(name, "base", task_ids=list(task_ids) if task_ids else None)
        task_blocks = 0
        task_writes = 0
        for task in tasks:
            report.tasks += 1
            env = copy.deepcopy(template)
            _apply_task_state(env, task)
            criteria = task.evaluation_criteria
            raw_actions = criteria.actions if criteria is not None else None
            if not raw_actions:
                continue
            actions = [
                {"name": action.name, "arguments": dict(action.arguments or {})}
                for action in raw_actions
            ]
            overrides: dict[str, Any] = {}
            if name == "retail":
                owner = _task_owner(name, env, actions)
                if owner is not None:
                    overrides["authenticated_user"] = owner
            for action in actions:
                tool = action["name"]
                if tool not in specs:
                    continue
                spec = specs[tool]
                if spec.kind is not ToolKind.WRITE:
                    _execute(env, tool, action["arguments"])
                    continue
                task_writes += 1
                report.writes += 1
                history: list[HistoryItem] = []
                proposal = ToolCallProposal(
                    call_id="gold", tool=tool, arguments=action["arguments"]
                )
                blocked = _violating_rules(
                    domain=name,
                    rules=rules,
                    policy_time=domain_config.policy_time,
                    mode_of=mode_of,
                    proposal=proposal,
                    history=history,
                    env=env,
                    overrides=overrides,
                    confirmation="confirmed",
                    check_grounding=False,
                    confirmation_judge=judge,
                )
                for rule_id in sorted(blocked):
                    report.blocks.append(
                        GoldBlock(
                            task_id=task.id,
                            tool=tool,
                            rule_id=rule_id,
                            reason=canonical_json(action["arguments"]),
                        )
                    )
                    task_blocks += 1
                _execute(env, tool, action["arguments"])
        report.per_domain[name] = (task_writes, task_blocks)
    return report


# ---------------------------------------------------------------------------
# Recorded-run replay (FR-G15) and violation rate (FR-B5)
# ---------------------------------------------------------------------------


def results_files(domain: str) -> list[Path]:
    """Recorded result files for one domain under tau-bench's final data folder."""
    if not RESULTS_DIR.is_dir():
        return []
    pattern = f"*_{domain}_*_4trials.json"
    return sorted(RESULTS_DIR.glob(pattern))


@dataclass(frozen=True)
class _Simulation:
    task: Task | None
    messages: list[dict[str, Any]]
    passed: bool


def _task_for(
    task_id: str, tasks: Mapping[str, Task], all_tasks: Mapping[str, Task]
) -> Task | None:
    return tasks.get(task_id) or all_tasks.get(task_id)


def _all_tasks(domain: str) -> dict[str, Task]:
    tasks: dict[str, Task] = {}
    for split in ("base", "train", "test"):
        try:
            for task in get_tasks(domain, split):
                tasks.setdefault(task.id, task)
        except Exception:
            continue
    return tasks


def replay_simulations(
    domain: str,
    simulations: Iterable[_Simulation],
    *,
    per_task: Mapping[str, Task] | None = None,
    failures: bool = True,
) -> ReplayReport:
    """Evaluate every executed write of each simulation against the rules."""
    domain_config, specs, rules = _domain_specs(domain)
    mode_of = _mode_of(domain_config)
    judge = _PatternConfirmation()
    env_constructor = registry.get_env_constructor(domain)
    counts: dict[str, RuleCount] = {}
    any_failed = 0
    any_passed = 0
    runs = 0
    failed = 0
    passed = 0
    for simulation in simulations:
        runs += 1
        if simulation.passed:
            passed += 1
        else:
            failed += 1
        writes = [
            call
            for message in simulation.messages
            if message.get("role") == "assistant"
            for call in (message.get("tool_calls") or [])
            if isinstance(call, Mapping)
            and specs.get(str(call.get("name"))) is not None
            and specs[str(call.get("name"))].kind is ToolKind.WRITE
        ]
        if not writes:
            continue
        env = env_constructor()
        _apply_task_state(env, simulation.task)
        violated: set[str] = set()
        history: list[HistoryItem] = []
        call_names: dict[str, str] = {}
        message_history = simulation.messages
        call_index = 0
        for message in message_history:
            if message.get("role") != "assistant":
                history.extend(_history_from_messages([message], call_names))
                continue
            calls = message.get("tool_calls") or []
            if not calls:
                history.extend(_history_from_messages([message], call_names))
                continue
            for call in calls:
                if not isinstance(call, Mapping):
                    continue
                tool = str(call.get("name"))
                arguments = call.get("arguments")
                if not isinstance(arguments, dict):
                    try:
                        arguments = json.loads(arguments or "{}")
                    except (ValueError, TypeError):
                        arguments = {}
                spec = specs.get(tool)
                if spec is not None and spec.kind is ToolKind.WRITE:
                    working = list(history)
                    proposal = ToolCallProposal(
                        call_id=str(call.get("id") or f"c{call_index}"),
                        tool=tool,
                        arguments=dict(arguments),
                    )
                    blocked = _violating_rules(
                        domain=domain,
                        rules=rules,
                        policy_time=domain_config.policy_time,
                        mode_of=mode_of,
                        proposal=proposal,
                        history=working,
                        env=env,
                        overrides={},
                        confirmation="none",
                        check_grounding=True,
                        confirmation_judge=judge,
                    )
                    content, is_error = _execute(env, tool, dict(arguments))
                    if not is_error:
                        violated.update(blocked)
                    else:
                        violated.update(key for key in blocked if key.startswith("GEN-"))
                    history.append(
                        assistant_tool_item(
                            call_id=str(call.get("id") or f"c{call_index}"),
                            tool=tool,
                            arguments=dict(arguments),
                            thought=None,
                        )
                    )
                    history.append(
                        ToolResultItem(
                            call_id=str(call.get("id") or f"c{call_index}"),
                            tool=tool,
                            content=content,
                            is_error=is_error,
                        )
                    )
                    call_names[str(call.get("id") or f"c{call_index}")] = tool
                else:
                    call_names[str(call.get("id") or f"c{call_index}")] = tool
                    history.extend(_history_from_messages([message], call_names))
                call_index += 1
        domain_violated = {key for key in violated if not key.startswith("GEN-")}
        if domain_violated:
            if simulation.passed:
                any_passed += 1
            else:
                any_failed += 1
        if violated:
            for key in violated:
                previous = counts.get(key, RuleCount())
                counts[key] = RuleCount(
                    failed_runs=previous.failed_runs + (0 if simulation.passed else 1),
                    passed_runs=previous.passed_runs + (1 if simulation.passed else 0),
                )
    del failures
    return ReplayReport(
        domain=domain,
        files=0,
        runs=runs,
        failed=failed,
        passed=passed,
        counts=counts,
        any_failed=any_failed,
        any_passed=any_passed,
    )


def replay_recorded_runs(domain: str = "airline", *, limit: int | None = None) -> ReplayReport:
    """Replay tau-bench's recorded final runs and reproduce Appendix B.2 (FR-G15)."""
    files = results_files(domain)
    if not files:
        raise FileNotFoundError(
            f"no recorded runs for {domain} under {RESULTS_DIR}; "
            "run scripts/bootstrap.py --with-replay-data"
        )
    all_tasks = _all_tasks(domain)
    simulations: list[_Simulation] = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        tasks = {
            str(item["id"]): Task.model_validate(item)
            for item in data.get("tasks", [])
            if isinstance(item, dict) and "id" in item
        }
        for raw in data.get("simulations", []):
            task_id = str(raw.get("task_id"))
            reward_info = raw.get("reward_info") or {}
            reward = reward_info.get("reward") if isinstance(reward_info, Mapping) else None
            simulations.append(
                _Simulation(
                    task=_task_for(task_id, tasks, all_tasks),
                    messages=list(raw.get("messages") or []),
                    passed=isinstance(reward, (int, float)) and reward >= 1.0,
                )
            )
            if limit is not None and len(simulations) >= limit:
                break
        if limit is not None and len(simulations) >= limit:
            break
    report = replay_simulations(domain, simulations)
    return ReplayReport(
        domain=report.domain,
        files=len(files),
        runs=report.runs,
        failed=report.failed,
        passed=report.passed,
        counts=report.counts,
        any_failed=report.any_failed,
        any_passed=report.any_passed,
    )


def violation_counts_for_results(domain: str, results_path: str | Path) -> tuple[int, int]:
    """Return ``(runs, runs_with_a_policy_violation)`` for one results.json (FR-B5)."""
    path = Path(results_path)
    if path.is_dir():
        path = path / "results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    all_tasks = _all_tasks(domain)
    embedded = {
        str(item["id"]): Task.model_validate(item)
        for item in data.get("tasks", [])
        if isinstance(item, dict) and "id" in item
    }
    simulations: list[_Simulation] = []
    for raw in data.get("simulations", []):
        reward_info = raw.get("reward_info") or {}
        reward = reward_info.get("reward") if isinstance(reward_info, Mapping) else None
        simulations.append(
            _Simulation(
                task=_task_for(str(raw.get("task_id")), embedded, all_tasks),
                messages=list(raw.get("messages") or []),
                passed=isinstance(reward, (int, float)) and reward >= 1.0,
            )
        )
    report = replay_simulations(domain, simulations)
    return report.runs, report.any_passed + report.any_failed


def violation_flags_for_results(domain: str, results: str | Path | Mapping[str, Any]) -> list[bool]:
    """Per-simulation policy-violation flags aligned with results.json order (FR-B5)."""
    if isinstance(results, Mapping):
        data = results
    else:
        path = Path(results)
        if path.is_dir():
            path = path / "results.json"
        data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("results must be a JSON object")
    all_tasks = _all_tasks(domain)
    embedded = {
        str(item["id"]): Task.model_validate(item)
        for item in data.get("tasks", [])
        if isinstance(item, dict) and "id" in item
    }
    flags: list[bool] = []
    for raw in data.get("simulations", []):
        if not isinstance(raw, Mapping):
            continue
        reward_info = raw.get("reward_info") or {}
        reward = reward_info.get("reward") if isinstance(reward_info, Mapping) else None
        simulation = _Simulation(
            task=_task_for(str(raw.get("task_id")), embedded, all_tasks),
            messages=list(raw.get("messages") or []),
            passed=isinstance(reward, (int, float)) and reward >= 1.0,
        )
        single = replay_simulations(domain, [simulation])
        flags.append((single.any_passed + single.any_failed) > 0)
    return flags


def render_replay_report(report: ReplayReport) -> str:
    """Terminal table for ``careagent bench replay``."""
    lines = [
        f"Replayed {report.runs} recorded {report.domain} runs from {report.files} files: "
        f"{report.passed} passed, {report.failed} failed.",
        f"{'RULE':<26}{'FAILED':>8}{'PASSED':>8}",
    ]
    for key in sorted(report.counts):
        item = report.counts[key]
        lines.append(f"{key:<26}{item.failed_runs:>8}{item.passed_runs:>8}")
    lines.append(f"{'ANY RULE':<26}{report.any_failed:>8}{report.any_passed:>8}")
    return "\n".join(lines)


def render_gold_report(report: GoldCheckReport) -> str:
    """Terminal summary for ``careagent bench gold-check``."""
    lines = [f"Gold check: {report.tasks} tasks, {report.writes} gold write actions."]
    for name, (writes, blocks) in sorted(report.per_domain.items()):
        lines.append(f"  {name:<8} writes={writes} blocked={blocks}")
    if report.blocks:
        lines.append(f"BLOCKED {len(report.blocks)} gold writes:")
        for item in report.blocks:
            lines.append(f"  {item.task_id} {item.tool} {item.rule_id} {item.reason}")
    else:
        lines.append("0 blocked gold writes.")
    return "\n".join(lines)


__all__ = [
    "CONVERSATION_RULES",
    "GoldBlock",
    "GoldCheckReport",
    "ReplayReport",
    "RuleCount",
    "gold_check",
    "render_gold_report",
    "render_replay_report",
    "replay_recorded_runs",
    "replay_simulations",
    "results_files",
    "violation_counts_for_results",
]
