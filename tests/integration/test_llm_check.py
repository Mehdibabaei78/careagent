"""Integration tests for the ``careagent llm check`` capability probe (FR-I3).

Everything runs offline: ``FakeLLM`` stands in for the provider, and the CLI
tests monkeypatch the client factory so no network call is ever attempted.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from careagent import cli
from careagent.adapters.llm_fake import FakeLLM, call, error_reply, say
from careagent.core.errors import LLMUnavailable
from careagent.core.models import Usage
from careagent.llm_check import (
    MODEL_FIX,
    PROBE_CALL_ID,
    PROBE_INSTRUCTION,
    PROBE_SYSTEM_PROMPT,
    PROBE_TOOL_NAME,
    SYNTHETIC_FIX,
    SYNTHETIC_PROBE,
    TOOL_CALLING_PROBE,
    TOOL_CHOICE_FIX,
    TOOL_CHOICE_PROBE,
    CheckReport,
    run_llm_check,
)

runner = CliRunner()


def _probe_call(*, usage: Usage | None = None) -> object:
    return call(PROBE_TOOL_NAME, {"value": "ping"}, usage=usage)


def test_llm_check_passes_a_tool_capable_model() -> None:
    """FR-I3: a model that calls the probe tool, honours required tool_choice and
    accepts synthetic tool history passes all three checks."""
    llm = FakeLLM(
        [
            _probe_call(usage=Usage(input_tokens=10, output_tokens=2, cost_usd=0.001)),
            _probe_call(usage=Usage(input_tokens=12, output_tokens=3, cost_usd=0.002)),
            say("done", usage=Usage(input_tokens=20, output_tokens=1, cost_usd=0.003)),
        ]
    )

    report = run_llm_check(llm, "model-x")

    assert isinstance(report, CheckReport)
    assert report.ok is True
    assert [probe.name for probe in report.probes] == [
        TOOL_CALLING_PROBE,
        TOOL_CHOICE_PROBE,
        SYNTHETIC_PROBE,
    ]
    assert all(probe.ok for probe in report.probes)
    assert all(probe.fix is None for probe in report.probes)
    assert report.unsupported() == ()
    assert report.usage.input_tokens == 42
    assert report.usage.output_tokens == 6
    assert report.usage.cost_usd == pytest.approx(0.006)
    assert llm.remaining == 0


def test_llm_check_requests_cover_model_choice_and_synthetic_history() -> None:
    """FR-I3: each probe sends the model, tool schema and the expected
    tool_choice, and the third probe replays a synthetic tool call/result pair."""
    llm = FakeLLM([_probe_call(), _probe_call(), say("done")])

    run_llm_check(llm, "model-y")

    assert len(llm.requests) == 3
    assert [request.step for request in llm.requests] == [1, 2, 3]
    assert [request.tool_choice for request in llm.requests] == ["auto", "required", "auto"]
    for request in llm.requests:
        assert request.model == "model-y"
        assert request.system_prompt == PROBE_SYSTEM_PROMPT
        assert request.session_id == "llm-check"
        assert request.args == {}
        assert len(request.tools) == 1
        function = request.tools[0]["function"]
        assert request.tools[0]["type"] == "function"
        assert function["name"] == PROBE_TOOL_NAME
        assert function["parameters"]["required"] == ["value"]

    for request in llm.requests[:2]:
        assert request.messages == [{"role": "user", "content": PROBE_INSTRUCTION}]

    history = llm.requests[2].messages
    assert [message["role"] for message in history] == ["user", "assistant", "tool", "user"]
    assert history[1]["tool_calls"][0]["id"] == PROBE_CALL_ID
    assert history[1]["tool_calls"][0]["function"]["name"] == PROBE_TOOL_NAME
    assert history[2]["tool_call_id"] == PROBE_CALL_ID
    assert history[2]["name"] == PROBE_TOOL_NAME
    assert history[2]["content"] == "pong"


def test_llm_check_reports_required_tool_choice_gap_with_fix() -> None:
    """FR-I3: a model that answers in text when tool_choice is required is
    reported as unsupported together with the config fix."""
    llm = FakeLLM([_probe_call(), say("I cannot call tools"), say("done")])

    report = run_llm_check(llm, "model-z")

    assert report.ok is False
    failed = report.unsupported()
    assert [probe.name for probe in failed] == [TOOL_CHOICE_PROBE]
    assert failed[0].detail == (
        "model replied with text instead of calling careagent_probe: I cannot call tools"
    )
    assert failed[0].fix == TOOL_CHOICE_FIX

    rendered = report.render()
    assert "model: model-z" in rendered
    assert "OK          tool_calling: model returned a careagent_probe tool call" in rendered
    assert "UNSUPPORTED tool_choice_required: model replied with text" in rendered
    assert f"fix: {TOOL_CHOICE_FIX}" in rendered
    assert "result: UNSUPPORTED (1 of 3 checks failed)" in rendered


def test_llm_check_describes_empty_and_long_text_replies() -> None:
    """FR-I3: empty text replies and long text replies are described clearly
    without dumping unbounded model output."""
    long_text = "x" * 200
    llm = FakeLLM([say(""), say(long_text), say("")])

    report = run_llm_check(llm, "model-t")

    first, second, third = report.probes
    assert first.ok is False
    assert first.detail == "model returned an empty reply instead of calling careagent_probe"
    assert first.fix == MODEL_FIX
    assert second.ok is False
    prefix = "model replied with text instead of calling careagent_probe: "
    assert second.detail.startswith(prefix)
    excerpt = second.detail[len(prefix) :]
    assert excerpt.endswith("...")
    assert len(excerpt) <= 80 + len("...")
    assert third.ok is False
    assert third.detail == "model returned an empty reply"
    assert third.fix == SYNTHETIC_FIX
    assert "result: UNSUPPORTED (3 of 3 checks failed)" in report.render()


def test_llm_check_reports_wrong_tool_and_provider_error() -> None:
    """FR-I3: a wrong tool name and a provider exception each fail only their
    own probe and surface the provider message."""
    llm = FakeLLM(
        [
            call("some_other_tool", {"value": "ping"}),
            error_reply(LLMUnavailable("quota exceeded")),
            say("done"),
        ]
    )

    report = run_llm_check(llm, "model-w")

    first, second, third = report.probes
    assert first.ok is False
    assert first.detail == "model called the wrong tool(s): some_other_tool"
    assert first.fix == MODEL_FIX
    assert second.ok is False
    assert second.detail == "provider error: quota exceeded"
    assert second.fix == TOOL_CHOICE_FIX
    assert third.ok is True
    assert report.usage.input_tokens == 0
    assert report.usage.output_tokens == 0
    rendered = report.render()
    assert "result: UNSUPPORTED (2 of 3 checks failed)" in rendered
    assert "cost $0.0000" in rendered


def test_llm_check_accepts_a_tool_call_after_synthetic_history() -> None:
    """FR-I3: the synthetic-history probe also passes when the model answers
    with a tool call instead of plain text."""
    llm = FakeLLM([_probe_call(), _probe_call(), _probe_call()])

    report = run_llm_check(llm, "model-c")

    assert report.ok is True
    assert report.probes[2].detail == "model accepted a history with a synthetic tool call"


def test_llm_check_sums_usage_and_marks_unknown_cost() -> None:
    """FR-I3: usage is summed across probes and an unknown cost stays unknown."""
    llm = FakeLLM(
        [
            _probe_call(usage=Usage(input_tokens=5, output_tokens=1, cost_usd=None)),
            _probe_call(usage=Usage(input_tokens=7, output_tokens=2, cost_usd=0.5)),
            error_reply(LLMUnavailable("down")),
        ]
    )

    report = run_llm_check(llm, "model-u")

    assert report.usage.input_tokens == 12
    assert report.usage.output_tokens == 3
    assert report.usage.cost_usd is None
    rendered = report.render()
    assert "usage: 3 calls, 12 input tokens, 3 output tokens, cost unknown" in rendered
    assert "result: UNSUPPORTED (1 of 3 checks failed)" in rendered


def test_llm_check_cli_requires_a_model(monkeypatch: pytest.MonkeyPatch, repo_root: Path) -> None:
    """FR-I3: without --model and with no configured model, llm check exits 1
    with a message and never builds a provider client."""
    monkeypatch.chdir(repo_root)

    def fail_build(config: object) -> object:
        raise AssertionError("no client should be built without a model")

    monkeypatch.setattr(cli, "_build_llm", fail_build)

    result = runner.invoke(cli.app, ["llm", "check"])

    assert result.exit_code == 1
    assert (
        "No model configured: pass --model or set LLM_MODEL in .env or "
        "llm.model in config/default.yaml." in result.stderr
    )


def test_llm_check_cli_success_and_override(
    monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    """FR-I3: --model overrides the configured model and a passing report exits 0."""
    monkeypatch.chdir(repo_root)
    llm = FakeLLM(
        [
            _probe_call(usage=Usage(input_tokens=3, output_tokens=1, cost_usd=0.01)),
            _probe_call(usage=Usage(input_tokens=3, output_tokens=1, cost_usd=0.01)),
            say("done", usage=Usage(input_tokens=4, output_tokens=1, cost_usd=0.01)),
        ]
    )

    def build(config: object) -> FakeLLM:
        return llm

    monkeypatch.setattr(cli, "_build_llm", build)

    result = runner.invoke(cli.app, ["llm", "check", "--model", "gpt-override"])

    assert result.exit_code == 0
    assert "model: gpt-override" in result.stdout
    assert "result: OK" in result.stdout
    assert "usage: 3 calls, 10 input tokens, 3 output tokens, cost $0.0300" in result.stdout
    assert [request.model for request in llm.requests] == ["gpt-override"] * 3


def test_llm_check_cli_unsupported_model_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    """FR-I3: an unsupported model still prints the full report but exits 1."""
    monkeypatch.chdir(repo_root)
    llm = FakeLLM([_probe_call(), say("no tools here"), say("done")])
    monkeypatch.setattr(cli, "_build_llm", lambda config: llm)

    result = runner.invoke(cli.app, ["llm", "check", "--model", "weak-model"])

    assert result.exit_code == 1
    assert "UNSUPPORTED tool_choice_required" in result.stdout
    assert "fix: set llm.tool_choice: auto in config/default.yaml" in result.stdout
    assert "result: UNSUPPORTED (1 of 3 checks failed)" in result.stdout
