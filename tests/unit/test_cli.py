"""CLI skeleton, help snapshots, exit codes and doctor checks."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from careagent import cli
from careagent.cli import DoctorCheck, doctor_checks, format_doctor

runner = CliRunner()

HELP_TEXT = """\
Usage: careagent [OPTIONS] COMMAND [ARGS]...

  CareAgent: a guarded customer-service agent evaluated on tau-bench 2.0.

Options:
  --help  Show this message and exit.

Commands:
  doctor     Check Python, UTF-8, tau-bench, config and which API keys exist.
  chat       Chat with the agent while playing the customer.
  serve      Start the local web console (Chat, Approvals, Traces, Reports).
  llm        Model checks and probes.
  bench      Benchmark runs, gold checks and reports.
  trace      Inspect and replay session traces.
  approvals  Review human-in-the-loop approvals.
"""

BENCH_HELP_TEXT = """\
Usage: careagent bench [OPTIONS] COMMAND [ARGS]...

  Benchmark runs, gold checks and reports.

Options:
  --help  Show this message and exit.

Commands:
  run         Run a benchmark through tau2 run_domain.
  gold-check  Verify that guardrails never block gold write actions.
  replay      Replay recorded runs to recompute policy violations.
  report      Render Markdown and HTML reports from results.
"""


def _invoke(args: list[str]) -> Any:
    return runner.invoke(cli.app, args, prog_name="careagent")


def test_help_snapshot() -> None:
    """FR-I1: `careagent --help` lists every command group with its one-line help."""
    result = _invoke(["--help"])
    assert result.exit_code == 0
    assert result.stdout == HELP_TEXT


def test_bench_help_snapshot() -> None:
    """FR-I1: each command group has its own help listing its subcommands."""
    result = _invoke(["bench", "--help"])
    assert result.exit_code == 0
    assert result.stdout == BENCH_HELP_TEXT

    for group, commands in {
        "llm": ("check",),
        "trace": ("list", "show", "stats", "replay"),
        "approvals": ("list", "show", "decide"),
    }.items():
        sub = _invoke([group, "--help"])
        assert sub.exit_code == 0
        for command in commands:
            assert command in sub.stdout


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["llm", "check"], "llm check arrives in Phase 1; not available yet."),
        (
            ["llm", "check", "--model", "gpt-4.1"],
            "llm check arrives in Phase 1; not available yet.",
        ),
        (
            ["chat", "--domain", "mock"],
            "chat arrives in Phase 1; not available yet.",
        ),
        (
            ["chat", "--domain", "mock", "--as-task", "create_task_1"],
            "chat arrives in Phase 1; not available yet.",
        ),
        (
            ["bench", "gold-check"],
            "bench gold-check arrives in Phase 3; not available yet.",
        ),
        (
            ["bench", "gold-check", "--domain", "airline"],
            "bench gold-check arrives in Phase 3; not available yet.",
        ),
        (["bench", "replay"], "bench replay arrives in Phase 3; not available yet."),
        (
            ["bench", "replay", "--domain", "retail"],
            "bench replay arrives in Phase 3; not available yet.",
        ),
        (
            ["bench", "run", "--domain", "mock", "--variant", "full", "--split", "test"],
            "bench run arrives in Phase 5; not available yet.",
        ),
        (
            [
                "bench",
                "run",
                "--domain",
                "mock",
                "--variant",
                "full",
                "--split",
                "train",
                "--trials",
                "2",
                "--profile",
                "dev",
                "--yes",
            ],
            "bench run arrives in Phase 5; not available yet.",
        ),
        (["bench", "report"], "bench report arrives in Phase 5; not available yet."),
        (
            ["bench", "report", "--results", "results.json"],
            "bench report arrives in Phase 5; not available yet.",
        ),
        (["trace", "list"], "trace list arrives in Phase 2; not available yet."),
        (
            ["trace", "list", "--run", "run-1"],
            "trace list arrives in Phase 2; not available yet.",
        ),
        (["trace", "show", "s1"], "trace show arrives in Phase 2; not available yet."),
        (["trace", "stats"], "trace stats arrives in Phase 2; not available yet."),
        (
            ["trace", "stats", "--run", "run-1"],
            "trace stats arrives in Phase 2; not available yet.",
        ),
        (["trace", "replay", "f.jsonl"], "trace replay arrives in Phase 2; not available yet."),
        (["approvals", "list"], "approvals list arrives in Phase 4; not available yet."),
        (
            ["approvals", "list", "--all"],
            "approvals list arrives in Phase 4; not available yet.",
        ),
        (["approvals", "show", "a1"], "approvals show arrives in Phase 4; not available yet."),
        (
            ["approvals", "decide", "a1", "--decision", "approve"],
            "approvals decide arrives in Phase 4; not available yet.",
        ),
        (
            ["approvals", "decide", "a1", "--decision", "reject", "--reason", "risky"],
            "approvals decide arrives in Phase 4; not available yet.",
        ),
        (
            [
                "approvals",
                "decide",
                "a1",
                "--decision",
                "edit",
                "--reason",
                "lower amount",
                "--arguments",
                '{"amount": 50}',
            ],
            "approvals decide arrives in Phase 4; not available yet.",
        ),
        (["serve"], "serve arrives in Phase 6; not available yet."),
        (
            ["serve", "--host", "127.0.0.1", "--port", "9000", "--allow-remote"],
            "serve arrives in Phase 6; not available yet.",
        ),
    ],
)
def test_stub_commands_exit_1_and_name_phase(args: list[str], message: str) -> None:
    """FR-I1: commands of later phases exit with code 1 and name their phase."""
    result = _invoke(args)
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == message + "\n"


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["frobnicate"],
        ["llm"],
        ["llm", "frobnicate"],
        ["chat"],
        ["trace", "show"],
        ["approvals", "show"],
        ["approvals", "decide", "a1", "--decision", "maybe"],
        ["approvals", "decide", "a1"],
        ["serve", "--port", "0"],
        ["serve", "--port", "70000"],
        [
            "bench",
            "run",
            "--domain",
            "mock",
            "--variant",
            "full",
            "--split",
            "test",
            "--trials",
            "0",
        ],
        ["bench", "run", "--domain", "mock", "--variant", "full"],
    ],
)
def test_usage_errors_exit_2(args: list[str]) -> None:
    """FR-I1: usage errors exit with code 2 and never reach the command body."""
    result = _invoke(args)
    assert result.exit_code == 2


def test_usage_error_messages() -> None:
    """FR-I1: missing options and unknown commands give click's standard messages."""
    missing = _invoke(["chat"])
    assert "Missing option '--domain'" in missing.output

    unknown = _invoke(["frobnicate"])
    assert "No such command 'frobnicate'." in unknown.output

    no_args = _invoke([])
    assert "Usage: careagent [OPTIONS] COMMAND [ARGS]..." in no_args.output

    bad_port = _invoke(["serve", "--port", "70000"])
    assert "--port" in bad_port.output
    assert "65535" in bad_port.output

    bad_trials = _invoke(
        [
            "bench",
            "run",
            "--domain",
            "mock",
            "--variant",
            "full",
            "--split",
            "test",
            "--trials",
            "0",
        ]
    )
    assert "--trials" in bad_trials.output
    assert "greater than or equal to 1" in bad_trials.output


def test_doctor_checks_on_real_repo_without_keys(repo_root: Path) -> None:
    """NFR-7: doctor on the real repo reports WARN (not FAIL) for missing API keys."""
    for name in list(os.environ):
        if name.startswith("CAREAGENT_"):
            os.environ.pop(name, None)
    checks = doctor_checks(
        repo_root=repo_root,
        env={},
        python_version=(3, 12),
        utf8_mode=True,
    )
    by_name = {check.name: check for check in checks}
    assert by_name["python"] == DoctorCheck("python", "OK", "3.12")
    assert by_name["utf8"] == DoctorCheck("utf8", "OK", "enabled")
    assert by_name["tau2_commit"] == DoctorCheck("tau2_commit", "OK", cli.TAU2_COMMIT[:12])
    assert by_name["tau2_data"].status == "OK"
    assert by_name["config"] == DoctorCheck("config", "OK", "default.yaml and 4 domain files")
    assert by_name["api_keys.OPENAI_API_KEY"] == DoctorCheck(
        "api_keys.OPENAI_API_KEY", "WARN", "not set"
    )
    assert by_name["api_keys.ANTHROPIC_API_KEY"] == DoctorCheck(
        "api_keys.ANTHROPIC_API_KEY", "WARN", "not set"
    )
    assert [check.status for check in checks].count("FAIL") == 0


def test_doctor_checks_set_api_keys_never_shows_values(repo_root: Path) -> None:
    """NFR-7: doctor only says whether a key is set, never prints its value."""
    secret = "sk-test-super-secret-value-123456"
    checks = doctor_checks(
        repo_root=repo_root,
        env={"OPENAI_API_KEY": secret, "ANTHROPIC_API_KEY": "   "},
        python_version=(3, 12),
        utf8_mode=True,
    )
    by_name = {check.name: check for check in checks}
    assert by_name["api_keys.OPENAI_API_KEY"] == DoctorCheck("api_keys.OPENAI_API_KEY", "OK", "set")
    assert by_name["api_keys.ANTHROPIC_API_KEY"].status == "WARN"
    rendered = format_doctor(checks)
    assert secret not in rendered


def test_doctor_checks_failures(repo_root: Path, tmp_path: Path) -> None:
    """NFR-7: wrong Python, non-UTF-8 mode and a missing tau2 checkout are FAIL."""
    budget = {
        check.name: check
        for check in doctor_checks(
            repo_root=tmp_path,
            env={},
            python_version=(3, 11),
            utf8_mode=False,
        )
    }
    assert budget["python"].status == "FAIL"
    assert "requires 3.12" in budget["python"].detail
    assert "3.11" in budget["python"].detail
    assert budget["utf8"] == DoctorCheck("utf8", "FAIL", "disabled (restart with PYTHONUTF8=1)")
    assert budget["tau2_commit"].status == "FAIL"
    assert "scripts/bootstrap.py" in budget["tau2_commit"].detail
    assert budget["tau2_data"].status == "FAIL"
    assert "scripts/bootstrap.py" in budget["tau2_data"].detail
    assert budget["config"].status == "FAIL"


def test_format_doctor_aligns_columns() -> None:
    """NFR-7: format_doctor renders a deterministic, aligned table."""
    checks = [
        DoctorCheck("python", "OK", "3.12"),
        DoctorCheck("api_keys.OPENAI_API_KEY", "WARN", "not set"),
        DoctorCheck("x", "FAIL", "boom"),
    ]
    text = format_doctor(checks)
    assert text == (
        "OK   python                   3.12\n"
        "WARN api_keys.OPENAI_API_KEY  not set\n"
        "FAIL x                        boom"
    )


def test_doctor_command_exit_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    """NFR-7: the doctor command exits 0 with only warnings and 1 on any failure."""
    warns = [
        DoctorCheck("python", "OK", "3.12"),
        DoctorCheck("api_keys.OPENAI_API_KEY", "WARN", "not set"),
    ]
    monkeypatch.setattr(cli, "doctor_checks", lambda **kwargs: warns)
    ok = _invoke(["doctor"])
    assert ok.exit_code == 0
    assert "WARN api_keys.OPENAI_API_KEY  not set" in ok.stdout

    fails = [
        DoctorCheck("python", "OK", "3.12"),
        DoctorCheck("utf8", "FAIL", "disabled (restart with PYTHONUTF8=1)"),
    ]
    monkeypatch.setattr(cli, "doctor_checks", lambda **kwargs: fails)
    bad = _invoke(["doctor"])
    assert bad.exit_code == 1
    assert "FAIL utf8" in bad.stdout


def test_doctor_command_passes_live_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """NFR-7: the doctor command inspects cwd, environment and the interpreter flags."""
    captured: dict[str, object] = {}

    def fake_doctor_checks(**kwargs: Any) -> list[DoctorCheck]:
        captured.update(kwargs)
        return [DoctorCheck("python", "OK", "3.12")]

    monkeypatch.setattr(cli, "doctor_checks", fake_doctor_checks)
    result = _invoke(["doctor"])
    assert result.exit_code == 0
    assert captured["repo_root"] == Path.cwd()
    assert captured["env"] is os.environ
    assert captured["python_version"] == (sys.version_info.major, sys.version_info.minor)
    assert captured["utf8_mode"] is (sys.flags.utf8_mode == 1)


def test_ensure_utf8_noop_when_already_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    """NFR-7: no re-exec happens when the interpreter already runs in UTF-8 mode."""
    calls: list[object] = []
    monkeypatch.setattr(cli.os, "execve", lambda *args: calls.append(args))

    monkeypatch.setattr(cli.sys, "flags", SimpleNamespace(utf8_mode=1))
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    cli._ensure_utf8()
    assert calls == []

    monkeypatch.setattr(cli.sys, "flags", SimpleNamespace(utf8_mode=0))
    monkeypatch.setenv("PYTHONUTF8", "1")
    cli._ensure_utf8()
    assert calls == []


def test_ensure_utf8_reexecs_with_pythonutf8(monkeypatch: pytest.MonkeyPatch) -> None:
    """NFR-7: without UTF-8 mode the CLI re-execs itself with PYTHONUTF8=1."""
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(cli.os, "execve", lambda *args: calls.append(args))
    monkeypatch.setattr(cli.os, "name", "posix")
    monkeypatch.setattr(cli.sys, "flags", SimpleNamespace(utf8_mode=0))
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setattr(cli.sys, "argv", ["careagent", "doctor", "--help"])

    cli._ensure_utf8()

    assert len(calls) == 1
    executable, argv, env = calls[0]
    assert executable == sys.executable
    assert argv == [sys.executable, "-m", "careagent.cli", "doctor", "--help"]
    assert isinstance(env, dict)
    assert env["PYTHONUTF8"] == "1"


def test_ensure_utf8_on_windows_spawns_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """NFR-7: on Windows the CLI runs a UTF-8 child process and propagates its exit code."""
    calls: list[tuple[object, ...]] = []
    done = SimpleNamespace(returncode=3)

    def fake_run(argv: list[str], **kwargs: Any) -> object:
        calls.append((argv, kwargs))
        return done

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    monkeypatch.setattr(cli.os, "name", "nt")
    monkeypatch.setattr(cli.sys, "flags", SimpleNamespace(utf8_mode=0))
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.setattr(cli.sys, "argv", ["careagent", "doctor"])

    with pytest.raises(SystemExit) as excinfo:
        cli._ensure_utf8()

    assert excinfo.value.code == 3
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == [sys.executable, "-m", "careagent.cli", "doctor"]
    assert kwargs["env"]["PYTHONUTF8"] == "1"
    assert kwargs["check"] is False


def test_main_calls_ensure_utf8_before_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """NFR-7: main() runs _ensure_utf8() and then launches the Typer app."""
    order: list[str] = []
    monkeypatch.setattr(cli, "_ensure_utf8", lambda: order.append("utf8"))
    monkeypatch.setattr(cli, "app", lambda: order.append("app"))
    cli.main()
    assert order == ["utf8", "app"]
