"""Command-line entry point.

Exit codes: 0 success, 1 failure, 2 usage error. The process restarts itself
in UTF-8 mode when Python was not started with it (NFR-7).
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import typer

from careagent.chat import ChatError, ChatSession, run_chat
from careagent.config import (
    DEFAULT_CONFIG_PATH,
    DOMAINS_DIR,
    AppConfig,
    ConfigError,
    load_config,
    load_domain_config,
    load_dotenv_into_environ,
)
from careagent.core.ports import LLMPort
from careagent.llm_check import run_llm_check

TAU2_COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
TAU2_DIR = Path("vendor") / "tau2-bench"
TAU2_DATA_DIR = TAU2_DIR / "data" / "tau2"
DOMAINS = ("airline", "retail", "telecom", "mock")
API_KEYS = ("LLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")

CheckStatus = Literal["OK", "WARN", "FAIL"]


@dataclass(frozen=True)
class DoctorCheck:
    name: str
    status: CheckStatus
    detail: str


def _check_python(python_version: tuple[int, int]) -> DoctorCheck:
    version = f"{python_version[0]}.{python_version[1]}"
    ok = python_version[:2] == (3, 12)
    return DoctorCheck(
        "python",
        "OK" if ok else "FAIL",
        version if ok else f"{version} (requires 3.12)",
    )


def _check_utf8(utf8_mode: bool) -> DoctorCheck:
    return DoctorCheck(
        "utf8",
        "OK" if utf8_mode else "FAIL",
        "enabled" if utf8_mode else "disabled (restart with PYTHONUTF8=1)",
    )


def _check_tau2_commit(repo_root: Path) -> DoctorCheck:
    tau2_dir = repo_root / TAU2_DIR
    if not (tau2_dir / ".git").exists():
        return DoctorCheck(
            "tau2_commit", "FAIL", f"{TAU2_DIR} is missing; run scripts/bootstrap.py"
        )
    try:
        done = subprocess.run(
            ["git", "-C", str(tau2_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return DoctorCheck("tau2_commit", "FAIL", f"git failed: {exc}")
    commit = done.stdout.strip()
    if done.returncode != 0 or not commit:
        return DoctorCheck("tau2_commit", "FAIL", "cannot read tau2-bench commit")
    if commit != TAU2_COMMIT:
        return DoctorCheck("tau2_commit", "FAIL", f"{commit} (expected {TAU2_COMMIT})")
    return DoctorCheck("tau2_commit", "OK", commit[:12])


def _check_tau2_data(repo_root: Path) -> DoctorCheck:
    domains_dir = repo_root / TAU2_DATA_DIR / "domains"
    if domains_dir.is_dir():
        return DoctorCheck("tau2_data", "OK", str(TAU2_DATA_DIR))
    return DoctorCheck(
        "tau2_data",
        "FAIL",
        f"{TAU2_DATA_DIR / 'domains'} is missing; run scripts/bootstrap.py",
    )


def _check_config(repo_root: Path) -> DoctorCheck:
    try:
        load_config(repo_root / DEFAULT_CONFIG_PATH)
        for domain in DOMAINS:
            load_domain_config(domain, repo_root / DOMAINS_DIR / f"{domain}.yaml")
    except ConfigError as exc:
        return DoctorCheck("config", "FAIL", str(exc))
    return DoctorCheck("config", "OK", f"default.yaml and {len(DOMAINS)} domain files")


def _check_api_keys(env: Mapping[str, str]) -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    for key in API_KEYS:
        present = bool(env.get(key, "").strip())
        checks.append(
            DoctorCheck(
                f"api_keys.{key}",
                "OK" if present else "WARN",
                "set" if present else "not set",
            )
        )
    return checks


def _check_llm_settings(repo_root: Path, env: Mapping[str, str]) -> list[DoctorCheck]:
    try:
        config = load_config(repo_root / DEFAULT_CONFIG_PATH, env=env)
    except ConfigError:
        return []
    return [
        DoctorCheck(
            "llm.model",
            "OK" if config.llm.model else "WARN",
            config.llm.model or "not set (use LLM_MODEL or llm.model)",
        ),
        DoctorCheck(
            "llm.fallback_models",
            "OK",
            ", ".join(config.llm.fallback_models) or "not set (optional)",
        ),
        DoctorCheck(
            "llm.base_url",
            "OK" if config.llm.base_url else "WARN",
            "set" if config.llm.base_url else "not set (provider default)",
        ),
    ]


def doctor_checks(
    *,
    repo_root: Path,
    env: Mapping[str, str],
    python_version: tuple[int, int],
    utf8_mode: bool,
) -> list[DoctorCheck]:
    """Run every doctor check against explicit inputs so it is testable."""
    return [
        _check_python(python_version),
        _check_utf8(utf8_mode),
        _check_tau2_commit(repo_root),
        _check_tau2_data(repo_root),
        _check_config(repo_root),
        *_check_llm_settings(repo_root, env),
        *_check_api_keys(env),
    ]


def format_doctor(checks: list[DoctorCheck]) -> str:
    width = max((len(check.name) for check in checks), default=0)
    return "\n".join(f"{check.status:<4} {check.name:<{width}}  {check.detail}" for check in checks)


app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
    help="CareAgent: a guarded customer-service agent evaluated on tau-bench 2.0.",
)

llm_app = typer.Typer(no_args_is_help=True, add_completion=False, rich_markup_mode=None)
bench_app = typer.Typer(no_args_is_help=True, add_completion=False, rich_markup_mode=None)
trace_app = typer.Typer(no_args_is_help=True, add_completion=False, rich_markup_mode=None)
approvals_app = typer.Typer(no_args_is_help=True, add_completion=False, rich_markup_mode=None)

app.add_typer(llm_app, name="llm", help="Model checks and probes.")
app.add_typer(bench_app, name="bench", help="Benchmark runs, gold checks and reports.")
app.add_typer(trace_app, name="trace", help="Inspect and replay session traces.")
app.add_typer(approvals_app, name="approvals", help="Review human-in-the-loop approvals.")


@app.command()
def doctor() -> None:
    """Check Python, UTF-8, tau-bench, config and which API keys exist."""
    checks = doctor_checks(
        repo_root=Path.cwd(),
        env=os.environ,
        python_version=(sys.version_info.major, sys.version_info.minor),
        utf8_mode=sys.flags.utf8_mode == 1,
    )
    typer.echo(format_doctor(checks))
    if any(check.status == "FAIL" for check in checks):
        raise typer.Exit(code=1)


def _build_llm(config: AppConfig) -> LLMPort:
    """Create the provider client for the configured model (lazy import)."""
    from careagent.adapters.llm_litellm import LiteLLMClient

    return LiteLLMClient.from_config(config.llm)


def _build_chat_session(
    domain: str,
    llm: LLMPort,
    *,
    task_id: str | None,
    config: AppConfig,
) -> ChatSession:
    """Create the environment-backed chat session (lazy import)."""
    from careagent.adapters.tau2.chat import build_chat_session
    from careagent.trace.writer import TraceRecorder

    recorder = TraceRecorder(
        runs_dir=config.trace.dir,
        redact_pii=config.trace.redact_pii,
    )
    return build_chat_session(
        domain,
        llm,
        task_id=task_id,
        model=config.llm.model or "fake",
        tool_choice=config.llm.tool_choice,
        llm_args=config.llm.args,
        trace=recorder,
        app_config=config,
        prompter=_prompt_approval,
        refusal_handler=_report_edit_refusal,
    )


def _prompt_approval(request: Any) -> Any:
    """Inline reviewer prompt for chat prompt mode (FR-H2, FR-H3)."""
    import json

    from careagent.core.models import ApprovalDecision
    from careagent.core.ports import SystemClock
    from careagent.hitl.view import render_approval_request

    typer.echo("")
    typer.echo(render_approval_request(request, now=SystemClock().now()))
    while True:
        line = _read_line("Decision [approve/reject/edit] (reject): ")
        if line is None:
            return ApprovalDecision(
                type="rejected", approval_id=request.approval_id, reason="no reviewer input"
            )
        choice = line.strip().lower()
        if choice in ("", "r", "reject", "no"):
            reason_line = _read_line("Reason (optional): ")
            reason = (
                reason_line.strip()
                if reason_line is not None and reason_line.strip()
                else "rejected by the reviewer"
            )
            return ApprovalDecision(type="rejected", approval_id=request.approval_id, reason=reason)
        if choice in ("a", "approve", "yes"):
            return ApprovalDecision(type="approved", approval_id=request.approval_id)
        if choice in ("e", "edit"):
            args_line = _read_line("Replacement arguments as JSON: ")
            if args_line is None:
                return ApprovalDecision(
                    type="rejected", approval_id=request.approval_id, reason="no reviewer input"
                )
            try:
                parsed = json.loads(args_line)
            except json.JSONDecodeError as exc:
                typer.echo(f"invalid JSON: {exc.msg}")
                continue
            if not isinstance(parsed, dict):
                typer.echo("arguments must be a JSON object")
                continue
            reason_line = _read_line("Reason (optional): ")
            edit_reason = (
                reason_line.strip() if reason_line is not None and reason_line.strip() else None
            )
            return ApprovalDecision(
                type="edited",
                approval_id=request.approval_id,
                arguments=parsed,
                reason=edit_reason,
            )
        typer.echo("Please type approve, reject or edit.")


def _report_edit_refusal(exc: Any) -> None:
    """Show a refused edit to the reviewer; the request stays pending (FR-H4)."""
    typer.echo(f"Edit refused by rule {exc.rule_id}: {exc.reason}")
    typer.echo(f"Next: {exc.next}")


def _read_line(prompt: str) -> str | None:
    """Write a prompt and read one line; ``None`` on end of input."""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    line = sys.stdin.readline()
    if line == "":
        return None
    return line.rstrip("\r\n")


@llm_app.command("check")
def llm_check(
    model: str | None = typer.Option(None, "--model", help="Model name to test."),
) -> None:
    """Verify the chosen model supports tool calling and tool_choice."""
    try:
        config = load_config()
        chosen = model or config.llm.model
        if not chosen:
            typer.echo(
                "No model configured: pass --model or set LLM_MODEL in .env or "
                "llm.model in config/default.yaml.",
                err=True,
            )
            raise typer.Exit(code=1)
        report = run_llm_check(_build_llm(config), chosen)
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(report.render())
    if not report.ok:
        raise typer.Exit(code=1)


@app.command()
def chat(
    domain: str = typer.Option(..., "--domain", help="Domain to chat in."),
    as_task: str | None = typer.Option(None, "--as-task", help="Play customer for this task id."),
) -> None:
    """Chat with the agent while playing the customer."""
    if domain not in DOMAINS:
        typer.echo(
            f"Unknown domain {domain!r}; choose one of: {', '.join(DOMAINS)}.",
            err=True,
        )
        raise typer.Exit(code=1)
    try:
        config = load_config()
        llm = _build_llm(config)
        session = _build_chat_session(domain, llm, task_id=as_task, config=config)
    except (ConfigError, ChatError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    run_chat(session, read_line=_read_line, write=typer.echo)


def _violation_provider(domain: str, results_file: Path) -> list[bool] | None:
    """Policy-violation flags per simulation for the report (FR-B5)."""
    if domain not in ("airline", "retail", "telecom"):
        return None
    from careagent.adapters.tau2.policy_replay import violation_flags_for_results

    return violation_flags_for_results(domain, results_file)


@bench_app.command("run")
def bench_run(
    domain: str = typer.Option(..., "--domain", help="Domain to benchmark."),
    variant: str = typer.Option(..., "--variant", help="Agent variant to run."),
    split: str = typer.Option(..., "--split", help="Task split (train, test, base)."),
    trials: int = typer.Option(1, "--trials", min=1, help="Trials per task."),
    profile: str = typer.Option("dev", "--profile", help="official or dev."),
    yes: bool = typer.Option(False, "--yes", help="Confirm the printed cost estimate."),
    seed: int | None = typer.Option(None, "--seed", help="Seed for tasks and trials."),
    judge_model: str | None = typer.Option(
        None, "--judge-model", help="Dev-profile NL-assertion judge model override."
    ),
    user_model: str | None = typer.Option(
        None, "--user-model", help="Dev-profile user simulator model override."
    ),
) -> None:
    """Run a benchmark through tau2 run_domain."""
    from careagent.adapters.tau2.runner import count_tasks
    from careagent.bench.budget import BudgetedLLM, RunBudget, confirm_run, estimate
    from careagent.bench.report import render_markdown
    from careagent.bench.variants import ALLOWED_SPLITS, run_benchmark, variant_config

    try:
        config = load_config()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    try:
        variant_config(variant)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if profile not in ("official", "dev"):
        typer.echo(f"Unknown profile {profile!r}; choose one of: official, dev.", err=True)
        raise typer.Exit(code=1)
    if split not in ALLOWED_SPLITS:
        typer.echo(f"Unknown split {split!r}; choose one of: train, test, base.", err=True)
        raise typer.Exit(code=1)
    try:
        task_count = count_tasks(domain, split)
    except Exception as exc:
        typer.echo(f"cannot load tasks for {domain!r}/{split!r}: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    cost_estimate = estimate(domain, task_count, trials, run_cap_usd=config.limits.usd_per_run)
    typer.echo(cost_estimate.render())
    if not yes:
        confirmed = confirm_run(
            cost_estimate.render(),
            yes=False,
            confirm=lambda _text: typer.confirm("Proceed with this paid run?", default=False),
        )
        if not confirmed:
            typer.echo("Run cancelled: pass --yes or confirm interactively.", err=True)
            raise typer.Exit(code=1)
    if config.llm.model is None:
        typer.echo(
            "No model configured: set LLM_MODEL in .env or llm.model in config/default.yaml.",
            err=True,
        )
        raise typer.Exit(code=1)
    budgeted = BudgetedLLM(_build_llm(config), RunBudget(config.limits.usd_per_run))
    try:
        report, run_dir = run_benchmark(
            domain=domain,
            variant_name=variant,
            split=split,
            trials=trials,
            profile=profile,
            config=config,
            llm=budgeted,
            agent_model=config.llm.model,
            seed=seed,
            judge_model=judge_model,
            user_model=user_model,
            violation_provider=_violation_provider,
        )
    except Exception as exc:
        typer.echo(f"benchmark failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(render_markdown(report))
    typer.echo(f"Report written to {run_dir / 'report.md'} and {run_dir / 'report.html'}")


@bench_app.command("gold-check")
def bench_gold_check(
    domain: str | None = typer.Option(None, "--domain", help="Limit to one domain."),
) -> None:
    """Verify that guardrails never block gold write actions."""
    from careagent.adapters.tau2.policy_replay import gold_check, render_gold_report

    report = gold_check(domain)
    typer.echo(render_gold_report(report))
    if not report.ok:
        raise typer.Exit(code=1)


@bench_app.command("replay")
def bench_replay(
    domain: str = typer.Option("airline", "--domain", help="Domain whose recorded runs to replay."),
) -> None:
    """Replay recorded runs to recompute policy violations."""
    from careagent.adapters.tau2.policy_replay import render_replay_report, replay_recorded_runs

    try:
        report = replay_recorded_runs(domain)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(render_replay_report(report))


def _latest_results() -> Path | None:
    """Most recently modified results.json under runs/, if any."""
    candidates = sorted(Path("runs").glob("*/results.json"), key=lambda item: item.stat().st_mtime)
    return candidates[-1] if candidates else None


@bench_app.command("report")
def bench_report(
    results: str | None = typer.Option(None, "--results", help="Path to a results.json file."),
) -> None:
    """Render Markdown and HTML reports from results."""
    from careagent.bench.report import build_report_from_results, render_html, render_markdown

    path = Path(results) if results is not None else _latest_results()
    if path is None:
        typer.echo("No results found under runs/; pass --results PATH.", err=True)
        raise typer.Exit(code=1)
    try:
        report = build_report_from_results(path, violation_provider=_violation_provider)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    markdown_text = render_markdown(report)
    html_text = render_html(report)
    target_dir = path.parent if path.is_file() else path
    target_dir.mkdir(parents=True, exist_ok=True)
    md_path = target_dir / "report.md"
    html_path = target_dir / "report.html"
    md_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(html_text, encoding="utf-8")
    typer.echo(markdown_text)
    typer.echo(f"Report written to {md_path} and {html_path}")


@trace_app.command("list")
def trace_list(
    run: str | None = typer.Option(None, "--run", help="Limit to one run id."),
) -> None:
    """List recorded sessions."""
    from careagent.trace.reader import list_sessions
    from careagent.trace.render import render_list

    try:
        sessions = list_sessions("runs", run=run)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(render_list(sessions))


@trace_app.command("show")
def trace_show(target: str = typer.Argument(..., help="Session id or trace file.")) -> None:
    """Show one session trace."""
    from careagent.trace.reader import read_records, resolve_trace_target, summarize_session
    from careagent.trace.render import render_show

    try:
        path = resolve_trace_target(target, "runs")
        records = read_records(path)
        summary = summarize_session(path)
    except (FileNotFoundError, ValueError, ConfigError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(render_show(records, summary=summary))


@trace_app.command("stats")
def trace_stats(
    run: str | None = typer.Option(None, "--run", help="Limit to one run id."),
) -> None:
    """Show aggregate trace statistics."""
    from careagent.trace.reader import list_sessions
    from careagent.trace.render import compute_stats, render_stats

    try:
        sessions = list_sessions("runs", run=run)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(render_stats(compute_stats(sessions)))


@trace_app.command("replay")
def trace_replay(file: str = typer.Argument(..., help="Trace file to replay.")) -> None:
    """Replay a recorded trace and check it is reproducible."""
    from careagent.trace.replay import ReplayError, replay_trace

    try:
        report = replay_trace(file)
    except (ReplayError, FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"replay OK: session {report.session_id}, {report.steps} steps, "
        f"{report.emissions} emitted actions matched"
    )


def _approval_store(config: AppConfig) -> Any:
    """Open the SQLite approval store under the configured run directory."""
    from careagent.hitl.store import ApprovalStore

    return ApprovalStore(Path(config.trace.dir) / "approvals.sqlite3")


@approvals_app.command("list")
def approvals_list(
    show_all: bool = typer.Option(False, "--all", help="Include decided requests."),
) -> None:
    """List approval requests."""
    from careagent.core.ports import SystemClock
    from careagent.hitl.store import ApprovalStateError
    from careagent.hitl.view import render_approval_list

    try:
        config = load_config()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    store = _approval_store(config)
    try:
        store.expire_overdue(SystemClock().now())
        rows = store.list_approvals(include_all=show_all)
    except ApprovalStateError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(render_approval_list(rows))


@approvals_app.command("show")
def approvals_show(approval_id: str = typer.Argument(..., help="Approval request id.")) -> None:
    """Show one approval request with its evidence."""
    from careagent.core.ports import SystemClock
    from careagent.hitl.store import ApprovalStateError
    from careagent.hitl.view import render_stored_approval

    try:
        config = load_config()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    store = _approval_store(config)
    try:
        store.expire_overdue(SystemClock().now())
        row = store.get(approval_id)
    except ApprovalStateError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(render_stored_approval(row, now=SystemClock().now()))


@approvals_app.command("decide")
def approvals_decide(
    approval_id: str = typer.Argument(..., help="Approval request id."),
    decision: Literal["approve", "reject", "edit"] = typer.Option(
        ..., "--decision", help="approve, reject or edit."
    ),
    reason: str | None = typer.Option(None, "--reason", help="Reason for the decision."),
    arguments: str | None = typer.Option(
        None, "--arguments", help="Replacement JSON arguments when editing."
    ),
) -> None:
    """Approve, reject or edit a pending request."""
    import json

    from careagent.core.models import ApprovalDecision
    from careagent.core.ports import SystemClock
    from careagent.guard.engine import GuardEngine
    from careagent.hitl.gateway import ApprovalGateway, EditRefused
    from careagent.hitl.store import ApprovalStateError

    try:
        config = load_config()
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    store = _approval_store(config)
    clock = SystemClock()
    try:
        store.expire_overdue(clock.now())
        row = store.get(approval_id)
    except ApprovalStateError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    parsed_args: dict[str, Any] | None = None
    if decision == "edit":
        if arguments is None:
            typer.echo("--arguments JSON is required when editing.", err=True)
            raise typer.Exit(code=1)
        try:
            loaded = json.loads(arguments)
        except json.JSONDecodeError as exc:
            typer.echo(f"invalid JSON for --arguments: {exc.msg}", err=True)
            raise typer.Exit(code=1) from exc
        if not isinstance(loaded, dict):
            typer.echo("--arguments must be a JSON object.", err=True)
            raise typer.Exit(code=1)
        parsed_args = dict(loaded)
    state = store.load_state(row.session_id)
    guard: GuardEngine | None = None
    try:
        domain = state.domain if state is not None else "mock"
        guard = GuardEngine(domain=domain, domain_config=load_domain_config(domain))
    except ConfigError:
        guard = None
    gateway = ApprovalGateway(store=store, mode="queue", clock=clock, guard=guard)
    if decision == "approve":
        reviewer_decision = ApprovalDecision(
            type="approved", approval_id=approval_id, reason=reason
        )
    elif decision == "reject":
        reviewer_decision = ApprovalDecision(
            type="rejected", approval_id=approval_id, reason=reason
        )
    else:
        reviewer_decision = ApprovalDecision(
            type="edited", approval_id=approval_id, arguments=parsed_args, reason=reason
        )
    try:
        outcome = gateway.decide(approval_id, reviewer_decision, actor="cli")
    except EditRefused as exc:
        typer.echo(
            f"Edit refused by rule {exc.rule_id}: {exc.reason}. Next: {exc.next}. "
            "The request stays pending.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    except ApprovalStateError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    suffix = f" ({outcome.reason})" if outcome.reason else ""
    typer.echo(f"Approval {outcome.approval_id}: {outcome.status}{suffix}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", min=1, max=65535, help="Bind port."),
    allow_remote: bool = typer.Option(False, "--allow-remote", help="Allow a non-loopback host."),
) -> None:
    """Start the local web console (Chat, Approvals, Traces, Reports)."""
    from careagent.console.app import ConsoleConfigError, run_console

    try:
        run_console(host=host, port=port, allow_remote=allow_remote)
    except ConsoleConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


def _ensure_utf8() -> None:
    """Restart this process in UTF-8 mode when needed (NFR-7)."""
    if sys.flags.utf8_mode or os.environ.get("PYTHONUTF8") == "1":
        return
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    argv = [sys.executable, "-m", "careagent.cli", *sys.argv[1:]]
    if os.name == "nt":
        done = subprocess.run(argv, env=env, check=False)
        raise SystemExit(done.returncode)
    os.execve(sys.executable, argv, env)


def main() -> None:
    _ensure_utf8()
    load_dotenv_into_environ()
    app()


if __name__ == "__main__":
    main()
