"""Cost estimation, confirmation and run-level budget cap (FR-B8).

Estimates come from the per-domain token means in Appendix F. The printed
range is "no caching" (every input token charged) to "full caching" (only a
small prefix charged). Simulator and judge costs are shown separately because
the run-level cap covers agent calls only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from careagent.core.models import LLMReply, LLMRequest
from careagent.core.ports import LLMPort

# (agent input, agent output, simulator input, simulator output) per conversation.
DOMAIN_TOKEN_MEANS: dict[str, tuple[int, int, int, int]] = {
    "airline": (49_167, 817, 5_623, 242),
    "retail": (57_119, 794, 5_780, 249),
    "telecom": (134_694, 1_276, 81_925, 630),
    "mock": (4_000, 200, 500, 50),
}
CACHED_INPUT_FRACTION = 0.1


@dataclass(frozen=True)
class PriceModel:
    """Dollar price per million tokens."""

    input_per_million: float = 2.0
    output_per_million: float = 8.0


@dataclass(frozen=True)
class BudgetEstimate:
    """Printed estimate shown before any paid benchmark run."""

    domain: str
    tasks: int
    trials: int
    conversations: int
    agent_input_tokens: int
    agent_output_tokens: int
    simulator_input_tokens: int
    simulator_output_tokens: int
    cost_low_usd: float
    cost_high_usd: float
    run_cap_usd: float
    price: PriceModel

    def render(self) -> str:
        """Deterministic multi-line estimate for the terminal."""
        return "\n".join(
            [
                "Benchmark run estimate:",
                f"  domain: {self.domain}",
                (
                    f"  tasks x trials: {self.tasks} x {self.trials} = "
                    f"{self.conversations} conversations"
                ),
                f"  agent input tokens: ~{self.agent_input_tokens:,}",
                f"  agent output tokens: ~{self.agent_output_tokens:,}",
                f"  simulator input tokens: ~{self.simulator_input_tokens:,} (cost comes on top)",
                f"  simulator output tokens: ~{self.simulator_output_tokens:,} (cost comes on top)",
                (
                    "  agent cost range (no caching / full caching): "
                    f"${self.cost_high_usd:.2f} - ${self.cost_low_usd:.2f}"
                ),
                f"  run-level cap (agent calls only): ${self.run_cap_usd:.2f}",
                "  note: simulator and judge costs come on top of the agent estimate.",
            ]
        )


class BudgetExceeded(Exception):
    """The run-level agent cost cap has been reached; no further calls are allowed."""


def estimate(
    domain: str,
    tasks: int,
    trials: int,
    *,
    prices: PriceModel | None = None,
    run_cap_usd: float = 25.0,
) -> BudgetEstimate:
    """Estimate tokens and a cost range for one variant, tasks x trials run (FR-B8)."""
    if tasks < 0 or trials < 0:
        raise ValueError("tasks and trials must not be negative")
    if domain not in DOMAIN_TOKEN_MEANS:
        raise ValueError(f"unknown domain {domain!r}")
    price = prices if prices is not None else PriceModel()
    agent_in, agent_out, sim_in, sim_out = DOMAIN_TOKEN_MEANS[domain]
    conversations = tasks * trials
    total_in = agent_in * conversations
    total_out = agent_out * conversations
    high = (
        total_in / 1_000_000 * price.input_per_million
        + total_out / 1_000_000 * price.output_per_million
    )
    cached_in = int(total_in * CACHED_INPUT_FRACTION)
    low = (
        cached_in / 1_000_000 * price.input_per_million
        + total_out / 1_000_000 * price.output_per_million
    )
    return BudgetEstimate(
        domain=domain,
        tasks=tasks,
        trials=trials,
        conversations=conversations,
        agent_input_tokens=total_in,
        agent_output_tokens=total_out,
        simulator_input_tokens=sim_in * conversations,
        simulator_output_tokens=sim_out * conversations,
        cost_low_usd=low,
        cost_high_usd=high,
        run_cap_usd=run_cap_usd,
        price=price,
    )


def confirm_run(
    estimate_text: str,
    *,
    yes: bool,
    confirm: Callable[[str], bool] | None = None,
) -> bool:
    """Require ``--yes`` or an explicit interactive confirmation (FR-B8)."""
    if yes:
        return True
    if confirm is None:
        return False
    return bool(confirm(estimate_text))


class RunBudget:
    """Tracks agent-call spend against a run-level cap (FR-B8, FR-G11)."""

    def __init__(self, cap_usd: float) -> None:
        self.cap_usd = cap_usd
        self.spent_usd = 0.0

    @property
    def remaining_usd(self) -> float:
        return max(self.cap_usd - self.spent_usd, 0.0)

    def can_spend(self) -> bool:
        return self.spent_usd < self.cap_usd

    def check(self) -> None:
        """Raise ``BudgetExceeded`` when the cap has been reached."""
        if not self.can_spend():
            raise BudgetExceeded(
                f"run-level cost cap reached: ${self.spent_usd:.4f} of ${self.cap_usd:.4f}"
            )

    def record(self, cost_usd: float | None) -> None:
        """Add known cost; an unknown cost is never counted as zero."""
        if cost_usd is not None:
            self.spent_usd += max(cost_usd, 0.0)


class BudgetedLLM:
    """LLM wrapper that stops calls once the run-level cap is reached."""

    def __init__(self, llm: LLMPort, budget: RunBudget) -> None:
        self._llm = llm
        self.budget = budget

    def complete(self, request: LLMRequest) -> LLMReply:
        self.budget.check()
        reply = self._llm.complete(request)
        self.budget.record(reply.usage.cost_usd)
        return reply


__all__ = [
    "CACHED_INPUT_FRACTION",
    "DOMAIN_TOKEN_MEANS",
    "BudgetEstimate",
    "BudgetExceeded",
    "BudgetedLLM",
    "PriceModel",
    "RunBudget",
    "confirm_run",
    "estimate",
]
