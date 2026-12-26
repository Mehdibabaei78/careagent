"""Benchmark metrics: pass^k, violation rate and paired bootstrap (FR-B4, FR-B5)."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ConversationResult:
    """One scored conversation (one task, one trial) for one variant."""

    task_id: str
    trial: int
    passed: bool
    infra_error: bool = False
    violation: bool = False
    termination_reason: str = "unknown"
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    latency_ms: int = 0
    blocks: int = 0
    approvals: int = 0


@dataclass(frozen=True)
class VariantMetrics:
    """Aggregate metrics of one variant."""

    conversations: int
    scored: int
    infra_errors: int
    infra_error_rate: float
    pass_hat: dict[int, float]
    violation_rate: float
    blocks_per_100: float
    approvals_per_100: float
    mean_llm_calls: float
    mean_input_tokens: float
    mean_output_tokens: float
    mean_cost_usd: float | None
    mean_latency_ms: float
    termination_reasons: dict[str, int]


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap 95% interval for variant minus baseline."""

    difference: float
    low: float
    high: float
    resamples: int
    seed: int
    pairs: int


def pass_hat_k(num_trials: int, success_count: int, k: int) -> float:
    """pass^k = C(c, k) / C(n, k), identical to tau-bench's own ``pass_hat_k``."""
    if num_trials < k:
        raise ValueError(f"Number of trials {num_trials} is less than k {k}.")
    if success_count < 0 or success_count > num_trials:
        raise ValueError("success_count must be between 0 and num_trials")
    return math.comb(success_count, k) / math.comb(num_trials, k)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_metrics(
    conversations: Sequence[ConversationResult],
    *,
    trials: int | None = None,
) -> VariantMetrics:
    """Aggregate pass^1..pass^k and the other report metrics (FR-B4, FR-B5)."""
    total = len(conversations)
    scored = [item for item in conversations if not item.infra_error]
    infra = total - len(scored)
    by_task: dict[str, list[ConversationResult]] = {}
    for item in scored:
        by_task.setdefault(item.task_id, []).append(item)
    max_k = (
        trials if trials is not None else max((len(items) for items in by_task.values()), default=0)
    )
    pass_hat: dict[int, float] = {}
    for k in range(1, max_k + 1):
        values = [
            pass_hat_k(len(items), sum(1 for entry in items if entry.passed), k)
            for items in by_task.values()
            if len(items) >= k
        ]
        if values:
            pass_hat[k] = _mean(values)
    scored_count = len(scored)
    violations = sum(1 for item in scored if item.violation)
    blocks = sum(item.blocks for item in conversations)
    approvals = sum(item.approvals for item in conversations)
    costs = [item.cost_usd for item in scored]
    mean_cost: float | None
    if not costs or any(cost is None for cost in costs):
        mean_cost = None if costs else 0.0
    else:
        mean_cost = _mean([float(cost) for cost in costs if cost is not None])
    reasons = Counter(item.termination_reason for item in conversations)
    return VariantMetrics(
        conversations=total,
        scored=scored_count,
        infra_errors=infra,
        infra_error_rate=(infra / total) if total else 0.0,
        pass_hat=pass_hat,
        violation_rate=(violations / scored_count) if scored_count else 0.0,
        blocks_per_100=(100.0 * blocks / total) if total else 0.0,
        approvals_per_100=(100.0 * approvals / total) if total else 0.0,
        mean_llm_calls=_mean([float(item.llm_calls) for item in scored]),
        mean_input_tokens=_mean([float(item.input_tokens) for item in scored]),
        mean_output_tokens=_mean([float(item.output_tokens) for item in scored]),
        mean_cost_usd=mean_cost,
        mean_latency_ms=_mean([float(item.latency_ms) for item in scored]),
        termination_reasons=dict(sorted(reasons.items())),
    )


def task_pass_rates(conversations: Sequence[ConversationResult]) -> dict[str, float]:
    """Per-task pass^1 over scored conversations (used for paired comparisons)."""
    grouped: dict[str, list[bool]] = {}
    for item in conversations:
        if item.infra_error:
            continue
        grouped.setdefault(item.task_id, []).append(item.passed)
    return {task: sum(values) / len(values) for task, values in sorted(grouped.items())}


def paired_bootstrap(
    baseline: Sequence[float],
    variant: Sequence[float],
    *,
    seed: int = 12345,
    resamples: int = 2000,
) -> BootstrapResult:
    """Paired bootstrap 95% interval for the mean difference (FR-B4)."""
    if len(baseline) != len(variant):
        raise ValueError("paired samples must have the same length")
    if not baseline:
        raise ValueError("paired samples must not be empty")
    diffs = [float(v) - float(b) for b, v in zip(baseline, variant, strict=True)]
    point = _mean(diffs)
    rng = random.Random(seed)
    count = len(diffs)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(count):
            total += diffs[rng.randrange(count)]
        means.append(total / count)
    means.sort()
    low_index = int(0.025 * (resamples - 1))
    high_index = int(0.975 * (resamples - 1))
    return BootstrapResult(
        difference=point,
        low=means[low_index],
        high=means[high_index],
        resamples=resamples,
        seed=seed,
        pairs=count,
    )


def paired_task_bootstrap(
    baseline: Sequence[ConversationResult],
    variant: Sequence[ConversationResult],
    *,
    seed: int = 12345,
    resamples: int = 2000,
) -> BootstrapResult | None:
    """Paired bootstrap over shared tasks' pass^1 (variant minus baseline)."""
    base_rates = task_pass_rates(baseline)
    var_rates = task_pass_rates(variant)
    shared = sorted(set(base_rates) & set(var_rates))
    if not shared:
        return None
    return paired_bootstrap(
        [base_rates[task] for task in shared],
        [var_rates[task] for task in shared],
        seed=seed,
        resamples=resamples,
    )


__all__ = [
    "BootstrapResult",
    "ConversationResult",
    "VariantMetrics",
    "compute_metrics",
    "paired_bootstrap",
    "paired_task_bootstrap",
    "pass_hat_k",
    "task_pass_rates",
]
