"""Benchmark reports: Markdown and self-contained HTML with full stamps (FR-B4, B6, B7).

Reports separate ``infrastructure_error`` runs from agent failures, mark a
variant INVALID when more than 2% of its conversations end in
``infrastructure_error``, and stamp every result with the tau-bench commit,
git commit, config hash, all models, seed, trials, split, guard/HITL modes and
the official/dev profile flag.
"""

from __future__ import annotations

import html
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from careagent.bench.metrics import (
    BootstrapResult,
    ConversationResult,
    VariantMetrics,
    compute_metrics,
    paired_task_bootstrap,
)
from careagent.trace.reader import read_records
from careagent.trace.writer import safe_session_filename

INFRA_ERROR_LIMIT = 0.02


class ReportStamps(BaseModel):
    """Everything a benchmark report must record for reproducibility (FR-B7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tau2_commit: str
    git_commit: str
    config_hash: str
    agent_model: str
    user_model: str
    judge_models: tuple[str, ...]
    seed: int | None
    trials: int
    split: str
    domain: str
    variant: str
    guard_mode: str
    hitl_mode: str
    official: bool


@dataclass(frozen=True)
class VariantReport:
    """Metrics and stamps of one variant."""

    variant: str
    stamps: ReportStamps
    conversations: tuple[ConversationResult, ...]
    metrics: VariantMetrics
    infra_error_items: tuple[dict[str, Any], ...]
    bootstrap: BootstrapResult | None


@dataclass(frozen=True)
class BenchmarkReport:
    """A full benchmark report over one or more variants."""

    domain: str
    split: str
    variants: tuple[VariantReport, ...]
    invalid_reasons: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.invalid_reasons

    def variant(self, name: str) -> VariantReport | None:
        return next((item for item in self.variants if item.variant == name), None)


def load_stamps(
    data: Mapping[str, Any],
    *,
    stamps_path: Path | None = None,
    variant: str | None = None,
) -> ReportStamps:
    """Read stamps from a sidecar file when present, else derive what results carry."""
    if stamps_path is not None and stamps_path.is_file():
        stamps = ReportStamps.model_validate_json(stamps_path.read_text(encoding="utf-8"))
        if variant is not None:
            stamps = stamps.model_copy(update={"variant": variant})
        return stamps
    info = data.get("info")
    info_map: Mapping[str, Any] = info if isinstance(info, Mapping) else {}
    agent_info = info_map.get("agent_info")
    user_info = info_map.get("user_info")
    env_info = info_map.get("environment_info")
    agent_map: Mapping[str, Any] = agent_info if isinstance(agent_info, Mapping) else {}
    user_map: Mapping[str, Any] = user_info if isinstance(user_info, Mapping) else {}
    env_map: Mapping[str, Any] = env_info if isinstance(env_info, Mapping) else {}
    raw_trials = info_map.get("num_trials")
    trials = raw_trials if isinstance(raw_trials, int) and not isinstance(raw_trials, bool) else 0
    raw_seed = info_map.get("seed")
    seed = raw_seed if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
    return ReportStamps(
        tau2_commit=str(info_map.get("git_commit", "unknown")),
        git_commit="unknown",
        config_hash="unknown",
        agent_model=str(agent_map.get("llm") or "unknown"),
        user_model=str(user_map.get("llm") or "unknown"),
        judge_models=("unknown",),
        seed=seed,
        trials=trials,
        split="unknown",
        domain=str(env_map.get("domain_name", "unknown")),
        variant=variant if variant is not None else "unknown",
        guard_mode="unknown",
        hitl_mode="unknown",
        official=False,
    )


def trace_counts_for_results(
    data: Mapping[str, Any],
    traces_dir: Path,
) -> dict[str, tuple[int, int]]:
    """Count blocks and approval requests per session id from trace files."""
    counts: dict[str, tuple[int, int]] = {}
    simulations = data.get("simulations")
    if not isinstance(simulations, list):
        return counts
    for simulation in simulations:
        if not isinstance(simulation, Mapping):
            continue
        messages = simulation.get("messages")
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            raw_data = message.get("raw_data")
            marker = raw_data.get("careagent") if isinstance(raw_data, Mapping) else None
            if not isinstance(marker, Mapping):
                continue
            session_id = marker.get("session_id")
            if not isinstance(session_id, str) or session_id in counts:
                continue
            path = traces_dir / f"{safe_session_filename(session_id)}.jsonl"
            if not path.is_file():
                continue
            blocks = 0
            approvals = 0
            try:
                records = read_records(path)
            except (OSError, ValueError):
                records = []
            for record in records:
                if record.type == "guardrail.evaluated":
                    verdict = record.payload.get("verdict")
                    if isinstance(verdict, Mapping) and verdict.get("type") == "block":
                        blocks += 1
                elif record.type in ("approval.requested", "approval.shadowed"):
                    approvals += 1
            counts[session_id] = (blocks, approvals)
    return counts


def parse_conversations(
    data: Mapping[str, Any],
    *,
    violations: Sequence[bool] | None = None,
    trace_counts: Mapping[str, tuple[int, int]] | None = None,
    blocks: Sequence[int] | None = None,
    approvals: Sequence[int] | None = None,
) -> list[ConversationResult]:
    """Turn a tau-bench results mapping into report records (FR-B4, FR-B5, FR-B6)."""
    simulations = data.get("simulations")
    if not isinstance(simulations, list):
        return []
    results: list[ConversationResult] = []
    for index, simulation in enumerate(simulations):
        if not isinstance(simulation, Mapping):
            continue
        raw_trial = simulation.get("trial")
        trial = raw_trial if isinstance(raw_trial, int) and not isinstance(raw_trial, bool) else 0
        termination = str(simulation.get("termination_reason") or "unknown")
        infra = termination == "infrastructure_error"
        reward_info = simulation.get("reward_info")
        reward_map: Mapping[str, Any] = reward_info if isinstance(reward_info, Mapping) else {}
        reward = reward_map.get("reward")
        passed = (
            not infra
            and isinstance(reward, (int, float))
            and not isinstance(reward, bool)
            and float(reward) >= 1.0
        )
        violation = (
            bool(violations[index]) if violations is not None and index < len(violations) else False
        )
        messages = simulation.get("messages")
        message_list: list[Any] = messages if isinstance(messages, list) else []
        llm_calls = 0
        input_tokens = 0
        output_tokens = 0
        numeric_costs: list[float] = []
        saw_cost = False
        session_ids: list[str] = []
        for message in message_list:
            if not isinstance(message, Mapping):
                continue
            raw_data = message.get("raw_data")
            marker = raw_data.get("careagent") if isinstance(raw_data, Mapping) else None
            if isinstance(marker, Mapping) and isinstance(marker.get("session_id"), str):
                session_ids.append(str(marker["session_id"]))
            if message.get("role") != "assistant":
                continue
            llm_calls += 1
            usage = message.get("usage")
            if isinstance(usage, Mapping):
                prompt = usage.get("prompt_tokens")
                completion = usage.get("completion_tokens")
                if isinstance(prompt, int) and not isinstance(prompt, bool):
                    input_tokens += prompt
                if isinstance(completion, int) and not isinstance(completion, bool):
                    output_tokens += completion
            saw_cost = True
            cost = message.get("cost")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                numeric_costs.append(float(cost))
        cost_usd: float | None
        if numeric_costs:
            cost_usd = sum(numeric_costs)
        elif saw_cost:
            cost_usd = None
        else:
            cost_usd = 0.0
        block_count = 0
        approval_count = 0
        if trace_counts is not None:
            for session_id in session_ids:
                pair = trace_counts.get(session_id)
                if pair is not None:
                    block_count += pair[0]
                    approval_count += pair[1]
        else:
            if blocks is not None and index < len(blocks):
                block_count = int(blocks[index])
            if approvals is not None and index < len(approvals):
                approval_count = int(approvals[index])
        duration = simulation.get("duration")
        latency_ms = (
            int(float(duration) * 1000)
            if isinstance(duration, (int, float)) and not isinstance(duration, bool)
            else 0
        )
        results.append(
            ConversationResult(
                task_id=str(simulation.get("task_id", "unknown")),
                trial=trial,
                passed=passed,
                infra_error=infra,
                violation=violation,
                termination_reason=termination,
                llm_calls=llm_calls,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                blocks=block_count,
                approvals=approval_count,
            )
        )
    return results


def build_report(
    *,
    domain: str,
    split: str,
    variants: Mapping[str, Sequence[ConversationResult]],
    stamps: Mapping[str, ReportStamps],
    baseline: str = "baseline",
    trials: int | None = None,
    bootstrap_seed: int = 12345,
    resamples: int = 2000,
) -> BenchmarkReport:
    """Compute metrics, paired intervals and the INVALID check for all variants."""
    computed: dict[str, VariantMetrics] = {
        name: compute_metrics(conversations, trials=trials)
        for name, conversations in variants.items()
    }
    base_conversations = variants.get(baseline)
    invalid_reasons: list[str] = []
    variant_reports: list[VariantReport] = []
    for name, conversations in variants.items():
        metrics = computed[name]
        infra_items = tuple(
            {
                "task_id": item.task_id,
                "trial": item.trial,
                "termination_reason": item.termination_reason,
            }
            for item in conversations
            if item.infra_error
        )
        if metrics.infra_error_rate > INFRA_ERROR_LIMIT:
            invalid_reasons.append(
                f"{name}: infrastructure_error rate {metrics.infra_errors}/{metrics.conversations} "
                f"({metrics.infra_error_rate * 100:.2f}%) is over 2%"
            )
        bootstrap: BootstrapResult | None = None
        if base_conversations is not None and name != baseline:
            bootstrap = paired_task_bootstrap(
                base_conversations,
                conversations,
                seed=bootstrap_seed,
                resamples=resamples,
            )
        variant_reports.append(
            VariantReport(
                variant=name,
                stamps=stamps[name],
                conversations=tuple(conversations),
                metrics=metrics,
                infra_error_items=infra_items,
                bootstrap=bootstrap,
            )
        )
    return BenchmarkReport(
        domain=domain,
        split=split,
        variants=tuple(variant_reports),
        invalid_reasons=tuple(invalid_reasons),
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _num(value: float) -> str:
    return f"{value:.4f}"


def _cost(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.4f}"


def _interval(result: BootstrapResult | None) -> str:
    if result is None:
        return "n/a"
    return f"{result.difference:+.4f} [{result.low:+.4f}, {result.high:+.4f}]"


def _stamps_row(stamps: ReportStamps) -> list[str]:
    return [
        stamps.variant,
        stamps.agent_model,
        stamps.user_model,
        ", ".join(stamps.judge_models) or "-",
        stamps.tau2_commit,
        stamps.git_commit,
        stamps.config_hash,
        "none" if stamps.seed is None else str(stamps.seed),
        str(stamps.trials),
        stamps.split,
        stamps.guard_mode,
        stamps.hitl_mode,
        "true" if stamps.official else "false",
    ]


STAMP_HEADER = (
    "variant",
    "agent_model",
    "user_model",
    "judge_models",
    "tau2_commit",
    "git_commit",
    "config_hash",
    "seed",
    "trials",
    "split",
    "guard",
    "hitl",
    "official",
)


def _summary_row(variant: VariantReport) -> list[str]:
    metrics = variant.metrics
    passes = " ".join(f"pass^{k}={_num(value)}" for k, value in sorted(metrics.pass_hat.items()))
    return [
        variant.variant,
        passes or "n/a",
        _pct(metrics.violation_rate),
        f"{metrics.blocks_per_100:.2f}",
        f"{metrics.approvals_per_100:.2f}",
        f"{metrics.mean_llm_calls:.2f}",
        f"{metrics.mean_input_tokens:,.1f}",
        f"{metrics.mean_output_tokens:,.1f}",
        _cost(metrics.mean_cost_usd),
        f"{metrics.mean_latency_ms:.1f}",
        f"{metrics.infra_errors}/{metrics.conversations}",
        _interval(variant.bootstrap),
    ]


SUMMARY_HEADER = (
    "variant",
    "pass^k",
    "violation_rate",
    "blocks_per_100",
    "approvals_per_100",
    "mean_llm_calls",
    "mean_input_tokens",
    "mean_output_tokens",
    "mean_cost",
    "mean_latency_ms",
    "infra_errors",
    "paired_diff_95ci_vs_baseline",
)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def render_markdown(report: BenchmarkReport) -> str:
    """Render a deterministic Markdown report (FR-B4, FR-B6, FR-B7)."""
    lines = [
        f"# CareAgent benchmark report: {report.domain} ({report.split})",
        "",
        f"Status: {'VALID' if report.valid else 'INVALID'}",
    ]
    if report.invalid_reasons:
        lines.append("")
        lines.append("Invalid reasons:")
        lines.extend(f"- {reason}" for reason in report.invalid_reasons)
    lines.extend(["", "## Stamps", ""])
    lines.extend(_table(STAMP_HEADER, [_stamps_row(variant.stamps) for variant in report.variants]))
    lines.extend(["", "## Summary", ""])
    lines.extend(_table(SUMMARY_HEADER, [_summary_row(variant) for variant in report.variants]))
    lines.extend(["", "## Termination reasons", ""])
    reasons: list[tuple[str, str, int]] = []
    for variant in report.variants:
        for reason, count in variant.metrics.termination_reasons.items():
            reasons.append((variant.variant, reason, count))
    lines.extend(_table(("variant", "reason", "count"), [list(map(str, row)) for row in reasons]))
    lines.extend(["", "## Infrastructure errors (listed separately)", ""])
    infra_rows: list[list[str]] = []
    for variant in report.variants:
        for item in variant.infra_error_items:
            infra_rows.append(
                [
                    variant.variant,
                    str(item["task_id"]),
                    str(item["trial"]),
                    str(item["termination_reason"]),
                ]
            )
    if infra_rows:
        lines.extend(_table(("variant", "task_id", "trial", "termination_reason"), infra_rows))
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def render_html(report: BenchmarkReport) -> str:
    """Render a self-contained HTML report with every dynamic value escaped."""
    esc = html.escape

    def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
        head = "".join(f"<th>{esc(str(cell))}</th>" for cell in header)
        body = "".join(
            "<tr>" + "".join(f"<td>{esc(str(cell))}</td>" for cell in row) + "</tr>" for row in rows
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    stamp_rows = [_stamps_row(variant.stamps) for variant in report.variants]
    summary_rows = [_summary_row(variant) for variant in report.variants]
    infra_rows = [
        [variant.variant, str(item["task_id"]), str(item["trial"]), str(item["termination_reason"])]
        for variant in report.variants
        for item in variant.infra_error_items
    ]
    reason_rows = [
        [variant.variant, reason, str(count)]
        for variant in report.variants
        for reason, count in variant.metrics.termination_reasons.items()
    ]
    status = "VALID" if report.valid else "INVALID"
    reasons_html = ""
    if report.invalid_reasons:
        reasons_html = (
            "<ul>"
            + "".join(f"<li>{esc(reason)}</li>" for reason in report.invalid_reasons)
            + "</ul>"
        )
    infra_html = (
        table(("variant", "task_id", "trial", "termination_reason"), infra_rows)
        if infra_rows
        else "<p>None.</p>"
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>CareAgent benchmark report: {esc(report.domain)} ({esc(report.split)})</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;margin:2rem;color:#1b1f23}"
        "table{border-collapse:collapse;margin:1rem 0;font-size:.9rem}"
        "th,td{border:1px solid #d0d7de;padding:.35rem .6rem;text-align:left}"
        "th{background:#f6f8fa}code{background:#f6f8fa;padding:.1rem .3rem}"
        "</style></head><body>"
        f"<h1>CareAgent benchmark report: {esc(report.domain)} ({esc(report.split)})</h1>"
        f"<p><strong>Status:</strong> {status}</p>{reasons_html}"
        "<h2>Stamps</h2>"
        f"{table(STAMP_HEADER, stamp_rows)}"
        "<h2>Summary</h2>"
        f"{table(SUMMARY_HEADER, summary_rows)}"
        "<h2>Termination reasons</h2>"
        f"{table(('variant', 'reason', 'count'), reason_rows)}"
        "<h2>Infrastructure errors (listed separately)</h2>"
        f"{infra_html}"
        "</body></html>\n"
    )


# ---------------------------------------------------------------------------
# Loading results files
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{path}: results file must contain a JSON object")
    return loaded


def _one_results(
    results_file: Path,
    *,
    variant: str | None,
    violation_provider: Callable[[str, Path], Sequence[bool] | None] | None,
    stamps_override: dict[str, Any] | None,
) -> tuple[str, list[ConversationResult], ReportStamps]:
    data = _load_json(results_file)
    stamps_path = results_file.parent / "stamps.json"
    stamps = load_stamps(data, stamps_path=stamps_path, variant=variant)
    if stamps_override:
        stamps = stamps.model_copy(update=stamps_override)
    traces_dir = results_file.parent / "traces"
    trace_counts = trace_counts_for_results(data, traces_dir) if traces_dir.is_dir() else None
    violations: Sequence[bool] | None = None
    if violation_provider is not None:
        violations = violation_provider(stamps.domain, results_file)
    conversations = parse_conversations(data, violations=violations, trace_counts=trace_counts)
    return stamps.variant, conversations, stamps


def build_report_from_results(
    results_path: str | Path,
    *,
    violation_provider: Callable[[str, Path], Sequence[bool] | None] | None = None,
    baseline: str = "baseline",
) -> BenchmarkReport:
    """Build a report from one results.json or a directory of variant subdirectories."""
    path = Path(results_path)
    if path.is_file():
        variant, conversations, stamps = _one_results(
            path, variant=None, violation_provider=violation_provider, stamps_override=None
        )
        return build_report(
            domain=stamps.domain,
            split=stamps.split,
            variants={variant: conversations},
            stamps={variant: stamps},
            baseline=baseline,
            trials=stamps.trials or None,
        )
    if not path.is_dir():
        raise FileNotFoundError(f"results path not found: {path}")
    candidates: list[tuple[str | None, Path]] = []
    root_results = path / "results.json"
    if root_results.is_file():
        candidates.append((path.name, root_results))
    for child in sorted(path.iterdir()):
        if child.is_dir():
            child_results = child / "results.json"
            if child_results.is_file():
                candidates.append((child.name, child_results))
    if not candidates:
        raise FileNotFoundError(f"no results.json found under {path}")
    variants: dict[str, list[ConversationResult]] = {}
    stamps_map: dict[str, ReportStamps] = {}
    domain = "unknown"
    split = "unknown"
    trials: int | None = None
    for name_hint, results_file in candidates:
        stamps_path = results_file.parent / "stamps.json"
        data = _load_json(results_file)
        raw_stamps = load_stamps(data, stamps_path=stamps_path, variant=name_hint)
        if raw_stamps.variant in ("unknown", "", ".") and name_hint is not None:
            raw_stamps = raw_stamps.model_copy(update={"variant": name_hint})
        traces_dir = results_file.parent / "traces"
        trace_counts = trace_counts_for_results(data, traces_dir) if traces_dir.is_dir() else None
        violations: Sequence[bool] | None = None
        if violation_provider is not None:
            violations = violation_provider(raw_stamps.domain, results_file)
        conversations = parse_conversations(data, violations=violations, trace_counts=trace_counts)
        variants[raw_stamps.variant] = conversations
        stamps_map[raw_stamps.variant] = raw_stamps
        if domain == "unknown" and raw_stamps.domain != "unknown":
            domain = raw_stamps.domain
        if split == "unknown" and raw_stamps.split != "unknown":
            split = raw_stamps.split
        if trials is None and raw_stamps.trials:
            trials = raw_stamps.trials
    return build_report(
        domain=domain,
        split=split,
        variants=variants,
        stamps=stamps_map,
        baseline=baseline,
        trials=trials,
    )


__all__ = [
    "INFRA_ERROR_LIMIT",
    "STAMP_HEADER",
    "SUMMARY_HEADER",
    "BenchmarkReport",
    "ReportStamps",
    "VariantReport",
    "build_report",
    "build_report_from_results",
    "load_stamps",
    "parse_conversations",
    "render_html",
    "render_markdown",
    "trace_counts_for_results",
]
