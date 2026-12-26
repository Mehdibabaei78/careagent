"""Benchmark variants, profiles, budget, metrics and reports.

Covers FR-B2, FR-B3, FR-B4, FR-B6, FR-B7, FR-B8, FR-B9.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from careagent import cli
from careagent.adapters.llm_fake import FakeLLM, say
from careagent.bench.budget import (
    BudgetedLLM,
    BudgetExceeded,
    PriceModel,
    RunBudget,
    confirm_run,
    estimate,
)
from careagent.bench.metrics import (
    ConversationResult,
    compute_metrics,
    paired_bootstrap,
    pass_hat_k,
)
from careagent.bench.report import (
    BenchmarkReport,
    ReportStamps,
    build_report,
    build_report_from_results,
    load_stamps,
    parse_conversations,
    render_html,
    render_markdown,
)
from careagent.bench.variants import (
    ALLOWED_SPLITS,
    VARIANTS,
    apply_profile,
    profile_settings,
    variant_config,
)
from careagent.core.models import LLMRequest, Usage

runner = CliRunner()


def _stamps(variant: str, **overrides: Any) -> ReportStamps:
    base: dict[str, Any] = {
        "tau2_commit": "tau2-sha-abc123",
        "git_commit": "git-sha-def456",
        "config_hash": "cfg-7890",
        "agent_model": "agent-model-x",
        "user_model": "user-model-y",
        "judge_models": ("judge-nl", "judge-comm"),
        "seed": 42,
        "trials": 2,
        "split": "train",
        "domain": "airline",
        "variant": variant,
        "guard_mode": "on",
        "hitl_mode": "shadow",
        "official": False,
    }
    base.update(overrides)
    return ReportStamps.model_validate(base)


def _conversations() -> dict[str, list[ConversationResult]]:
    baseline = [
        ConversationResult(
            task_id="1",
            trial=0,
            passed=False,
            violation=True,
            termination_reason="user_stop",
            llm_calls=6,
            input_tokens=1000,
            output_tokens=100,
            cost_usd=0.01,
            latency_ms=500,
            blocks=0,
            approvals=0,
        ),
        ConversationResult(
            task_id="1",
            trial=1,
            passed=False,
            violation=False,
            termination_reason="max_steps",
            llm_calls=10,
            input_tokens=2000,
            output_tokens=200,
            cost_usd=0.02,
            latency_ms=900,
            blocks=0,
            approvals=0,
        ),
        ConversationResult(
            task_id="2",
            trial=0,
            passed=True,
            violation=False,
            termination_reason="user_stop",
            llm_calls=4,
            input_tokens=500,
            output_tokens=50,
            cost_usd=0.005,
            latency_ms=300,
            blocks=1,
            approvals=0,
        ),
        ConversationResult(
            task_id="2",
            trial=1,
            passed=False,
            violation=False,
            termination_reason="user_stop",
            llm_calls=5,
            input_tokens=700,
            output_tokens=70,
            cost_usd=0.007,
            latency_ms=400,
            blocks=0,
            approvals=1,
        ),
    ]
    full = [
        ConversationResult(
            task_id="1",
            trial=0,
            passed=True,
            violation=False,
            termination_reason="user_stop",
            llm_calls=5,
            input_tokens=900,
            output_tokens=90,
            cost_usd=0.009,
            latency_ms=450,
            blocks=2,
            approvals=1,
        ),
        ConversationResult(
            task_id="1",
            trial=1,
            passed=True,
            violation=False,
            termination_reason="user_stop",
            llm_calls=5,
            input_tokens=950,
            output_tokens=95,
            cost_usd=0.0095,
            latency_ms=470,
            blocks=1,
            approvals=1,
        ),
        ConversationResult(
            task_id="2",
            trial=0,
            passed=True,
            violation=False,
            termination_reason="user_stop",
            llm_calls=4,
            input_tokens=500,
            output_tokens=50,
            cost_usd=0.005,
            latency_ms=300,
            blocks=0,
            approvals=0,
        ),
        ConversationResult(
            task_id="2",
            trial=1,
            passed=True,
            violation=False,
            termination_reason="user_stop",
            llm_calls=4,
            input_tokens=520,
            output_tokens=52,
            cost_usd=0.0051,
            latency_ms=310,
            blocks=1,
            approvals=0,
        ),
    ]
    return {"baseline": baseline, "full": full}


def sample_report() -> BenchmarkReport:
    """Deterministic report used by the golden test and render assertions."""
    variants = _conversations()
    return build_report(
        domain="airline",
        split="train",
        variants=variants,
        stamps={
            "baseline": _stamps("baseline", guard_mode="off", hitl_mode="off"),
            "full": _stamps("full"),
        },
        trials=2,
        resamples=300,
    )


# ---------------------------------------------------------------------------
# FR-B2, FR-B3, FR-B9 variants and profiles
# ---------------------------------------------------------------------------


def test_variant_config_snapshot_per_variant() -> None:
    """FR-B2: baseline is tau-bench llm_agent; react, react_guard and full layer guard/HITL."""
    assert variant_config("baseline").snapshot() == {
        "variant": "baseline",
        "agent": "baseline",
        "guard": False,
        "hitl_mode": "off",
        "description": "tau-bench llm_agent",
    }
    assert variant_config("react").snapshot() == {
        "variant": "react",
        "agent": "careagent",
        "guard": False,
        "hitl_mode": "off",
        "description": "CareAgent ReAct loop, guard off, HITL off",
    }
    assert variant_config("react_guard").snapshot() == {
        "variant": "react_guard",
        "agent": "careagent",
        "guard": True,
        "hitl_mode": "off",
        "description": "CareAgent ReAct loop with guardrails, HITL off",
    }
    assert variant_config("full").snapshot() == {
        "variant": "full",
        "agent": "careagent",
        "guard": True,
        "hitl_mode": "shadow",
        "description": "CareAgent ReAct loop with guardrails and shadow HITL",
    }
    assert set(VARIANTS) == {"baseline", "react", "react_guard", "full"}
    with pytest.raises(ValueError, match="unknown variant"):
        variant_config("nope")


def test_profiles_official_and_dev_with_judge_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-B3, FR-B9: splits; official keeps defaults; dev overrides and is not official."""
    assert ALLOWED_SPLITS == ("train", "test", "base")
    from tau2.evaluator import evaluator_nl_assertions

    original = evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS
    try:
        official = profile_settings(
            "official", user_model="dev-user", nl_assertion_model="dev-judge"
        )
        assert official.official is True
        assert official.user_model is None
        assert official.nl_assertion_model is None
        official_models = apply_profile(official, agent_model="my-agent")
        assert official_models["agent"] == "my-agent"
        assert official_models["nl_assertions"] == original
        assert original == evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS

        dev = profile_settings("dev", user_model="dev-user", nl_assertion_model="dev-judge")
        assert dev.official is False
        dev_models = apply_profile(dev, agent_model="my-agent")
        assert dev_models["user"] == "dev-user"
        assert dev_models["nl_assertions"] == "dev-judge"
        assert evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS == "dev-judge"
    finally:
        evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = original
    with pytest.raises(ValueError, match="unknown profile"):
        profile_settings("staging")


# ---------------------------------------------------------------------------
# FR-B8 budget and confirmation
# ---------------------------------------------------------------------------


def test_budget_estimate_render_and_confirmation() -> None:
    """FR-B8: estimate prints tasks x trials, tokens and a cost range; no run without yes."""
    est = estimate(
        "airline",
        tasks=10,
        trials=2,
        prices=PriceModel(input_per_million=2.0, output_per_million=8.0),
        run_cap_usd=25.0,
    )
    assert est.conversations == 20
    assert est.agent_input_tokens == 49_167 * 20
    assert est.agent_output_tokens == 817 * 20
    assert est.simulator_input_tokens == 5_623 * 20
    rendered = est.render()
    assert "tasks x trials: 10 x 2 = 20 conversations" in rendered
    assert "agent input tokens: ~983,340" in rendered
    assert "agent cost range (no caching / full caching):" in rendered
    assert "simulator and judge costs come on top" in rendered
    assert "run-level cap (agent calls only): $25.00" in rendered
    assert est.cost_high_usd > est.cost_low_usd > 0
    assert confirm_run(rendered, yes=True) is True
    assert confirm_run(rendered, yes=False) is False
    seen: list[str] = []

    def confirm(text: str) -> bool:
        seen.append(text)
        return True

    assert confirm_run(rendered, yes=False, confirm=confirm) is True
    assert seen == [rendered]
    with pytest.raises(ValueError, match="unknown domain"):
        estimate("banking_knowledge", 1, 1)


def test_run_budget_cap_stops_further_calls() -> None:
    """FR-B8: the run-level cap stops agent calls once reached."""
    usage_a = Usage(cost_usd=0.02)
    usage_b = Usage(cost_usd=0.02)
    llm = FakeLLM([say("one", usage=usage_a), say("two", usage=usage_b)])
    budget = RunBudget(cap_usd=0.02)
    wrapped = BudgetedLLM(llm, budget)
    request = LLMRequest(
        model="m",
        system_prompt="s",
        messages=[],
        tools=[],
        tool_choice="required",
        session_id="s1",
        step=1,
    )
    first = wrapped.complete(request)
    assert first.content == "one"
    assert budget.spent_usd == 0.02
    assert budget.remaining_usd == 0.0
    with pytest.raises(BudgetExceeded, match="cap"):
        wrapped.complete(request)
    assert len(llm.requests) == 1
    assert llm.remaining == 1
    unknown = RunBudget(cap_usd=1.0)
    unknown.record(None)
    assert unknown.spent_usd == 0.0
    assert RunBudget(cap_usd=0.0).can_spend() is False


# ---------------------------------------------------------------------------
# FR-B4 metrics
# ---------------------------------------------------------------------------


def test_pass_hat_matches_tau_and_hand_computed_metrics() -> None:
    """FR-B4: pass^k equals tau-bench's formula and hand-computed aggregate metrics."""
    from tau2.metrics.agent_metrics import pass_hat_k as tau_pass_hat_k

    for n in (1, 2, 3, 4):
        for c in range(n + 1):
            for k in range(1, n + 1):
                assert pass_hat_k(n, c, k) == tau_pass_hat_k(n, c, k)
    assert pass_hat_k(2, 1, 1) == 0.5
    assert pass_hat_k(2, 1, 2) == 0.0
    assert pass_hat_k(2, 2, 1) == 1.0
    assert pass_hat_k(2, 2, 2) == 1.0
    with pytest.raises(ValueError, match="less than k"):
        pass_hat_k(1, 1, 2)

    conversations = _conversations()
    baseline = compute_metrics(conversations["baseline"], trials=2)
    assert baseline.conversations == 4
    assert baseline.scored == 4
    assert baseline.pass_hat == {1: 0.25, 2: 0.0}
    assert baseline.violation_rate == 0.25
    assert baseline.blocks_per_100 == 25.0
    assert baseline.approvals_per_100 == 25.0
    assert baseline.mean_llm_calls == 6.25
    assert baseline.mean_input_tokens == 1050.0
    assert baseline.mean_output_tokens == 105.0
    assert baseline.mean_cost_usd == pytest.approx(0.0105)
    assert baseline.mean_latency_ms == 525.0
    assert baseline.termination_reasons == {"max_steps": 1, "user_stop": 3}

    full = compute_metrics(conversations["full"], trials=2)
    assert full.pass_hat == {1: 1.0, 2: 1.0}
    assert full.violation_rate == 0.0
    assert full.blocks_per_100 == 100.0
    assert full.approvals_per_100 == 50.0

    # A conversation with unknown cost makes the mean unknown, never zero.
    unknown_cost = [
        ConversationResult(
            task_id="1", trial=0, passed=True, cost_usd=None, termination_reason="user_stop"
        )
    ]
    assert compute_metrics(unknown_cost, trials=1).mean_cost_usd is None


def test_paired_bootstrap_is_seeded_and_brackets_the_difference() -> None:
    """FR-B4: the paired bootstrap interval uses a fixed seed and is reproducible."""
    baseline = [0.0, 0.0, 1.0, 1.0, 0.5]
    variant = [0.0, 1.0, 1.0, 1.0, 0.5]
    first = paired_bootstrap(baseline, variant, seed=7, resamples=400)
    second = paired_bootstrap(baseline, variant, seed=7, resamples=400)
    assert first == second
    assert first.difference == pytest.approx(0.2)
    assert first.low <= first.difference <= first.high
    assert first.pairs == 5
    assert first.seed == 7
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="not be empty"):
        paired_bootstrap([], [])


# ---------------------------------------------------------------------------
# FR-B6, FR-B7 report
# ---------------------------------------------------------------------------


def test_report_stamps_metrics_infra_errors_and_invalid_threshold() -> None:
    """FR-B6, FR-B7: full stamps, separate infra errors, INVALID above 2%."""
    report = sample_report()
    assert report.valid is True
    assert report.domain == "airline"
    assert report.split == "train"
    assert report.variant("baseline") is not None
    full = report.variant("full")
    assert full is not None
    assert full.bootstrap is not None
    assert full.bootstrap.difference == pytest.approx(0.75)
    assert full.bootstrap.low <= full.bootstrap.high
    stamps = full.stamps
    assert stamps.tau2_commit == "tau2-sha-abc123"
    assert stamps.git_commit == "git-sha-def456"
    assert stamps.config_hash == "cfg-7890"
    assert stamps.agent_model == "agent-model-x"
    assert stamps.user_model == "user-model-y"
    assert stamps.judge_models == ("judge-nl", "judge-comm")
    assert stamps.seed == 42
    assert stamps.trials == 2
    assert stamps.split == "train"
    assert stamps.guard_mode == "on"
    assert stamps.hitl_mode == "shadow"
    assert stamps.official is False

    with_infra = [
        ConversationResult(
            task_id="1",
            trial=0,
            passed=True,
            termination_reason="user_stop",
            llm_calls=3,
            cost_usd=0.01,
        ),
        ConversationResult(
            task_id="1",
            trial=1,
            passed=False,
            termination_reason="infrastructure_error",
            infra_error=True,
            cost_usd=0.0,
        ),
    ]
    stamps = {"react_guard": _stamps("react_guard")}
    valid_small = build_report(
        domain="airline",
        split="train",
        variants={"react_guard": with_infra},
        stamps=stamps,
        trials=2,
    )
    assert valid_small.variant("react_guard") is not None
    metrics = valid_small.variant("react_guard").metrics  # type: ignore[union-attr]
    assert metrics.infra_errors == 1
    assert metrics.scored == 1
    assert metrics.pass_hat == {1: 1.0}  # infra run is not scored
    assert valid_small.variant("react_guard").infra_error_items == (  # type: ignore[union-attr]
        {"task_id": "1", "trial": 1, "termination_reason": "infrastructure_error"},
    )
    assert valid_small.invalid_reasons and not valid_small.valid
    assert "over 2%" in valid_small.invalid_reasons[0]

    many_ok = [
        ConversationResult(task_id=str(i), trial=0, passed=True, termination_reason="user_stop")
        for i in range(100)
    ]
    many_ok[0] = ConversationResult(
        task_id="0",
        trial=0,
        passed=False,
        termination_reason="infrastructure_error",
        infra_error=True,
    )
    two_percent = build_report(
        domain="airline",
        split="train",
        variants={"react": many_ok},
        stamps={"react": _stamps("react")},
        trials=1,
    )
    assert two_percent.valid is True  # exactly 1% is under the 2% limit
    many_ok[1] = ConversationResult(
        task_id="1",
        trial=0,
        passed=False,
        termination_reason="infrastructure_error",
        infra_error=True,
    )
    many_ok[2] = ConversationResult(
        task_id="2",
        trial=0,
        passed=False,
        termination_reason="infrastructure_error",
        infra_error=True,
    )
    over_limit = build_report(
        domain="airline",
        split="train",
        variants={"react": many_ok},
        stamps={"react": _stamps("react")},
        trials=1,
    )
    assert over_limit.valid is False


def test_load_stamps_prefers_sidecar_and_falls_back_to_results_info(tmp_path: Path) -> None:
    """FR-B7: stamps come from the sidecar file; results info fills what it can."""
    data = {
        "info": {
            "git_commit": "tau2-info-sha",
            "num_trials": 3,
            "seed": 11,
            "agent_info": {"llm": "res-agent"},
            "user_info": {"llm": "res-user"},
            "environment_info": {"domain_name": "retail"},
        },
        "simulations": [],
    }
    derived = load_stamps(data)
    assert derived.tau2_commit == "tau2-info-sha"
    assert derived.agent_model == "res-agent"
    assert derived.user_model == "res-user"
    assert derived.domain == "retail"
    assert derived.trials == 3
    assert derived.seed == 11
    assert derived.official is False
    assert derived.variant == "unknown"

    sidecar = tmp_path / "stamps.json"
    written = _stamps("full", official=True)
    sidecar.write_text(written.model_dump_json(), encoding="utf-8")
    loaded = load_stamps(data, stamps_path=sidecar)
    assert loaded == written
    assert load_stamps(data, stamps_path=sidecar, variant="renamed").variant == "renamed"


def test_parse_conversations_aggregates_usage_cost_blocks_and_traces(tmp_path: Path) -> None:
    """FR-B4, FR-B5, FR-B6: results.json is parsed into report records with trace counts."""
    from careagent.core.models import TraceEvent
    from careagent.trace.writer import TraceRecorder

    recorder = TraceRecorder(runs_dir=tmp_path, run_id="r1", redact_pii=False)
    writer = recorder.for_session("sess-1")
    writer.emit(
        TraceEvent(
            type="guardrail.evaluated",
            step=1,
            payload={"verdict": {"type": "block", "rule_id": "R", "reason": "x", "next": "y"}},
        )
    )
    writer.emit(TraceEvent(type="approval.shadowed", step=1, payload={"approval_id": "a1"}))
    recorder.close()
    data = {
        "simulations": [
            {
                "task_id": "1",
                "trial": 0,
                "termination_reason": "user_stop",
                "reward_info": {"reward": 1.0},
                "duration": 1.5,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "hello",
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                        "cost": 0.001,
                        "raw_data": {"careagent": {"session_id": "sess-1", "step": 1}},
                    },
                ],
            },
            {
                "task_id": "2",
                "trial": 0,
                "termination_reason": "infrastructure_error",
                "reward_info": None,
                "duration": 0.0,
                "messages": [],
            },
            {
                "task_id": "3",
                "trial": 0,
                "termination_reason": "user_stop",
                "reward_info": {"reward": 0.0},
                "messages": [{"role": "assistant", "content": "x", "cost": None}],
            },
        ]
    }
    from careagent.bench.report import trace_counts_for_results

    traces_dir = tmp_path / "r1" / "traces"
    counts = trace_counts_for_results(data, traces_dir)
    assert counts == {"sess-1": (1, 1)}
    parsed = parse_conversations(data, violations=[True, False, False], trace_counts=counts)
    assert len(parsed) == 3
    first = parsed[0]
    assert first.passed is True
    assert first.violation is True
    assert first.llm_calls == 1
    assert first.input_tokens == 100
    assert first.output_tokens == 20
    assert first.cost_usd == 0.001
    assert first.latency_ms == 1500
    assert first.blocks == 1
    assert first.approvals == 1
    assert parsed[1].infra_error is True
    assert parsed[1].passed is False
    assert parsed[2].cost_usd is None


def test_report_markdown_and_html_render_and_escape() -> None:
    """FR-B7: Markdown and self-contained HTML include stamps; dynamic text is escaped."""
    report = sample_report()
    markdown = render_markdown(report)
    assert markdown.startswith("# CareAgent benchmark report: airline (train)\n")
    assert "Status: VALID" in markdown
    assert "tau2-sha-abc123" in markdown
    assert "git-sha-def456" in markdown
    assert "cfg-7890" in markdown
    assert "agent-model-x" in markdown
    assert "user-model-y" in markdown
    assert "judge-nl, judge-comm" in markdown
    assert "25.00%" in markdown
    assert "pass^1=0.2500 pass^2=0.0000" in markdown
    assert "| baseline |" in markdown
    assert "Infrastructure errors (listed separately)" in markdown

    html_text = render_html(report)
    assert "<!DOCTYPE html>" in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "<script" not in html_text.lower()
    assert "tau2-sha-abc123" in html_text

    evil = build_report(
        domain="airline",
        split="train",
        variants={
            "baseline": [
                ConversationResult(
                    task_id="<b>t</b>",
                    trial=0,
                    passed=True,
                    termination_reason="<script>alert('x')</script>",
                )
            ]
        },
        stamps={"baseline": _stamps("baseline", config_hash="<cfg&>")},
        trials=1,
    )
    evil_html = render_html(evil)
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in evil_html
    assert "<script>" not in evil_html
    assert "&lt;cfg&amp;&gt;" in evil_html


def test_markdown_report_matches_golden_fixture() -> None:
    """FR-B4, FR-B7: the fixture report renders byte-identically to the golden file."""
    golden = Path(__file__).resolve().parents[1] / "golden" / "bench_report.md"
    expected = golden.read_text(encoding="utf-8")
    assert render_markdown(sample_report()) == expected


def test_report_from_results_file_and_directory(tmp_path: Path) -> None:
    """FR-B4, FR-B6: bench report loads one results file or a directory of variants."""
    data = {
        "info": {"git_commit": "t", "num_trials": 1, "environment_info": {"domain_name": "mock"}},
        "simulations": [
            {
                "task_id": "1",
                "trial": 0,
                "termination_reason": "user_stop",
                "reward_info": {"reward": 1.0},
                "messages": [],
            }
        ],
    }
    one_dir = tmp_path / "run1"
    one_dir.mkdir()
    results_file = one_dir / "results.json"
    results_file.write_text(json.dumps(data), encoding="utf-8")
    (one_dir / "stamps.json").write_text(
        _stamps("full", domain="mock", split="test", trials=1).model_dump_json(),
        encoding="utf-8",
    )
    report = build_report_from_results(results_file)
    assert report.domain == "mock"
    assert report.split == "test"
    assert report.variant("full") is not None

    multi = tmp_path / "multi"
    for name in ("baseline", "full"):
        child = multi / name
        child.mkdir(parents=True)
        child_data = json.loads(json.dumps(data))
        child_data["simulations"][0]["reward_info"]["reward"] = 0.0 if name == "baseline" else 1.0
        (child / "results.json").write_text(json.dumps(child_data), encoding="utf-8")
        (child / "stamps.json").write_text(
            _stamps(name, domain="mock", split="test", trials=1).model_dump_json(),
            encoding="utf-8",
        )
    multi_report = build_report_from_results(multi)
    assert {variant.variant for variant in multi_report.variants} == {"baseline", "full"}
    assert multi_report.variant("full").bootstrap is not None  # type: ignore[union-attr]
    with pytest.raises(FileNotFoundError):
        build_report_from_results(tmp_path / "missing")


# ---------------------------------------------------------------------------
# CLI bench run / report
# ---------------------------------------------------------------------------


def test_cli_bench_run_prints_estimate_and_requires_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    """FR-B8: bench run prints tasks x trials, tokens and cost, and refuses without --yes."""
    monkeypatch.chdir(repo_root)
    from careagent.adapters.tau2 import runner as tau2_runner

    monkeypatch.setattr(tau2_runner, "count_tasks", lambda domain, split: 5)
    calls: list[object] = []
    monkeypatch.setattr(cli, "_build_llm", lambda config: calls.append(config))
    result = runner.invoke(
        cli.app,
        ["bench", "run", "--domain", "airline", "--variant", "full", "--split", "train"],
        input="n\n",
        prog_name="careagent",
    )
    assert result.exit_code == 1
    assert "tasks x trials: 5 x 1 = 5 conversations" in result.stdout
    assert "cost range" in result.stdout
    assert "simulator and judge costs come on top" in result.stdout
    assert "Run cancelled" in result.stderr
    assert calls == []

    no_input = runner.invoke(
        cli.app,
        ["bench", "run", "--domain", "airline", "--variant", "full", "--split", "train"],
        input="",
        prog_name="careagent",
    )
    assert no_input.exit_code == 1
    assert calls == []

    bad_variant = runner.invoke(
        cli.app,
        ["bench", "run", "--domain", "airline", "--variant", "nope", "--split", "train"],
        prog_name="careagent",
    )
    assert bad_variant.exit_code == 1
    assert "unknown variant" in bad_variant.stderr

    bad_split = runner.invoke(
        cli.app,
        ["bench", "run", "--domain", "airline", "--variant", "full", "--split", "heldout"],
        prog_name="careagent",
    )
    assert bad_split.exit_code == 1
    assert "Unknown split" in bad_split.stderr


def test_cli_bench_report_writes_markdown_and_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    """FR-B4, FR-B7: `bench report --results` writes report.md and report.html."""
    monkeypatch.chdir(repo_root)
    run_dir = tmp_path / "runx"
    run_dir.mkdir()
    results_file = run_dir / "results.json"
    results_file.write_text(
        json.dumps(
            {
                "info": {
                    "git_commit": "t",
                    "num_trials": 1,
                    "environment_info": {"domain_name": "mock"},
                },
                "simulations": [
                    {
                        "task_id": "1",
                        "trial": 0,
                        "termination_reason": "user_stop",
                        "reward_info": {"reward": 1.0},
                        "messages": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "stamps.json").write_text(
        _stamps("full", domain="mock", split="test", trials=1).model_dump_json(),
        encoding="utf-8",
    )
    result = runner.invoke(
        cli.app,
        ["bench", "report", "--results", str(results_file)],
        prog_name="careagent",
    )
    assert result.exit_code == 0
    assert "# CareAgent benchmark report: mock (test)" in result.stdout
    assert (run_dir / "report.md").read_text(encoding="utf-8").rstrip("\n") == (
        result.stdout.split("Report written to ")[0].rstrip("\n")
    )
    assert (run_dir / "report.html").is_file()
    missing = runner.invoke(
        cli.app,
        ["bench", "report", "--results", str(tmp_path / "nope.json")],
        prog_name="careagent",
    )
    assert missing.exit_code == 1
    assert "not found" in missing.stderr
