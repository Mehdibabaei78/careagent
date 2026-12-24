"""Integration tests for the customer chat session on real τ-bench envs (FR-I2).

The agent is always a ``FakeLLM`` script and no API key is present, so every
run is offline and deterministic.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

for _name in list(os.environ):
    if _name.endswith("_API_KEY"):
        del os.environ[_name]
os.environ["LOGURU_LEVEL"] = "ERROR"
os.environ["PYTHONUTF8"] = "1"

from tau2.runner.helpers import get_tasks  # noqa: E402

from careagent import cli  # noqa: E402
from careagent.adapters.llm_fake import FakeLLM, call, error_reply, say  # noqa: E402
from careagent.adapters.tau2.chat import (  # noqa: E402
    COMMANDS_HELP,
    DEFAULT_GREETING,
    MAX_TOOL_ROUNDS,
    NO_USER_TOOLS,
    Tau2ChatSession,
    build_chat_session,
    build_environment,
    get_task,
)
from careagent.chat import ChatError, run_chat  # noqa: E402
from careagent.core.errors import LLMUnavailable  # noqa: E402

runner = CliRunner()


def _drive(session: Tau2ChatSession, lines: list[str]) -> list[str]:
    remaining = list(lines)
    written: list[str] = []

    def read_line(prompt: str) -> str | None:
        if not remaining:
            return None
        return remaining.pop(0)

    run_chat(session, read_line=read_line, write=written.append)
    return written


def test_mock_chat_with_task_shows_cue_card_and_agent_reply() -> None:
    """FR-I2: --as-task loads the task scenario as a cue card and the FakeLLM
    answers what the customer types."""
    llm = FakeLLM([say("Sure, I can create that task for you.")])
    session = build_chat_session("mock", llm, task_id="create_task_1", model="fake")

    intro = session.intro()
    assert intro.startswith("CareAgent chat (domain: mock)")
    assert "Task: create_task_1" in intro
    assert "Cue card (you play the customer):" in intro
    assert "Persona:" in intro
    assert "Instructions:" in intro
    assert "Important Meeting" in intro
    assert COMMANDS_HELP in intro
    assert intro.endswith(f"Agent: {DEFAULT_GREETING}")

    assert session.send("I need to create a task called Important Meeting.") == (
        "Sure, I can create that task for you."
    )
    assert llm.remaining == 0
    assert len(llm.requests) == 1
    assert llm.requests[0].model == "fake"
    sent = llm.requests[0].messages
    assert any(message.get("role") == "user" for message in sent)
    assert any("Important Meeting" in str(message.get("content", "")) for message in sent)


def test_mock_chat_task_with_message_history_applies_initial_state() -> None:
    """FR-I2: a task whose initial state carries a message history is replayed
    into the environment before the chat starts."""
    task = get_task("mock", "update_task_with_message_history")
    env = build_environment("mock", task)
    assert len(env.get_user_tools()) == 2
    assert "notif_1" in env.to_json_str(env.use_user_tool("check_notifications"))

    llm = FakeLLM([])
    session = build_chat_session(
        "mock", llm, task_id="update_task_with_message_history", model="fake"
    )
    intro = session.intro()
    assert "Task: update_task_with_message_history" in intro
    assert "Continue the conversation about task management." in intro
    assert session.list_tools().startswith("Customer tools:")
    assert llm.requests == []


def test_mock_customer_tools_list_and_run() -> None:
    """FR-I2: /tools lists the mock customer tools and /do runs them."""
    llm = FakeLLM([])
    session = build_chat_session("mock", llm, model="fake")

    tools = session.list_tools()
    assert tools.splitlines()[0] == "Customer tools:"
    assert "  check_notifications(): " in tools
    assert "  dismiss_notification(notification_id): " in tools
    assert "notif_1" in session.run_tool("check_notifications", {})
    assert "dismissed" in session.run_tool("dismiss_notification", {"notification_id": "notif_1"})
    assert '"status": "read"' in session.run_tool("check_notifications", {})
    assert llm.requests == []


def test_mock_send_executes_agent_tool_calls_until_text_reply() -> None:
    """FR-I2: while the agent calls tools, the session executes them on the env
    and feeds the results back until the agent answers in text."""
    llm = FakeLLM(
        [
            call(
                "create_task",
                {
                    "user_id": "user_1",
                    "title": "Important Meeting",
                    "thought": "Create the task the customer asked for.",
                },
                call_id="call_create",
            ),
            say("The task was created successfully."),
        ]
    )
    session = build_chat_session("mock", llm, model="fake")

    assert session.send("Create a task called Important Meeting.") == (
        "The task was created successfully."
    )
    assert llm.remaining == 0
    assert len(llm.requests) == 2
    second_messages = llm.requests[1].messages
    tool_messages = [m for m in second_messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_create"
    assert tool_messages[0]["name"] == "create_task"
    assert "task_id" in str(tool_messages[0]["content"])
    assert "error" not in str(tool_messages[0]["content"])


def test_send_reports_agent_errors_instead_of_crashing() -> None:
    """FR-I2: an LLM failure during a chat turn is returned as an agent error line."""
    llm = FakeLLM([error_reply(LLMUnavailable("provider down"))])
    session = build_chat_session("mock", llm, model="fake")

    answer = session.send("hello")

    assert answer.startswith("Agent error: ")
    assert "provider down" in answer


def test_telecom_chat_tools_and_do_never_call_the_llm() -> None:
    """FR-I2: in telecom, /tools lists the customer's device tools and /do runs
    them against the environment without touching the model."""
    llm = FakeLLM([])
    session = build_chat_session("telecom", llm, model="fake")

    written = _drive(
        session,
        [
            "/tools",
            "/do check_status_bar",
            "/do check_app_status app_name=facebook",
            "/help",
            "/quit",
        ],
    )

    assert written[0] == session.intro()
    tools_output = written[1]
    tool_lines = tools_output.splitlines()
    assert tool_lines[0] == "Customer tools:"
    assert len(tool_lines) == 1 + 30
    assert any(line.startswith("  check_status_bar(): ") for line in tool_lines)
    assert any(line.startswith("  check_app_status(app_name): ") for line in tool_lines)
    assert "Status Bar:" in written[2]
    assert "App 'facebook' not found" in written[3]
    assert written[4].startswith("Commands:")
    assert llm.requests == []
    assert llm.remaining == 0


def test_telecom_chat_with_task_shows_cue_card() -> None:
    """FR-I2: a telecom task id seeds the environment and the cue card."""
    task = get_tasks("telecom")[0]
    llm = FakeLLM([])
    session = build_chat_session("telecom", llm, task_id=task.id, model="fake")

    intro = session.intro()
    assert f"Task: {task.id}" in intro
    assert "Cue card (you play the customer):" in intro
    assert str(task.user_scenario) in intro
    assert "Agent: " in intro
    assert llm.requests == []


def test_chat_tool_argument_errors_are_chat_errors() -> None:
    """FR-I2: /do validates the tool name, argument names and required arguments."""
    llm = FakeLLM([])
    session = build_chat_session("telecom", llm, model="fake")

    with pytest.raises(ChatError, match=re.escape("unknown customer tool 'nope'")):
        session.run_tool("nope", {})
    with pytest.raises(ChatError, match=re.escape("unknown argument 'foo'")):
        session.run_tool("check_status_bar", {"foo": "bar"})
    with pytest.raises(ChatError, match=re.escape("none")):
        session.run_tool("check_status_bar", {"foo": "bar"})
    with pytest.raises(ChatError, match=re.escape("missing required argument(s)")):
        session.run_tool("check_app_status", {})
    assert llm.requests == []


def test_domains_without_customer_tools_say_so() -> None:
    """FR-I2: airline and retail have no customer tools; /tools explains and
    /do refuses to run anything."""
    for domain in ("airline", "retail"):
        llm = FakeLLM([])
        session = build_chat_session(domain, llm, model="fake")
        assert session.list_tools() == NO_USER_TOOLS
        with pytest.raises(ChatError, match=re.escape(NO_USER_TOOLS)):
            session.run_tool("anything", {})
        assert llm.requests == []


def test_missing_task_and_unknown_task_id_are_chat_errors() -> None:
    """FR-I2: an unknown --as-task id fails with a clear ChatError."""
    with pytest.raises(ChatError, match=re.escape("was not found in domain 'mock'")):
        get_task("mock", "no_such_task")
    with pytest.raises(ChatError, match=re.escape("task 'no_such_task' was not found")):
        build_chat_session("mock", FakeLLM([]), task_id="no_such_task")


def test_tool_call_loop_terminates_within_agent_limits() -> None:
    """FR-I2: an agent that keeps calling tools is stopped by its iteration
    limit and the chat turn returns a graceful text reply, never hangs."""
    looping_calls = [
        call(
            "check_status_bar",
            {"thought": "check again"},
            call_id=f"call_{index}",
        )
        for index in range(MAX_TOOL_ROUNDS + 5)
    ]
    llm = FakeLLM(looping_calls)
    session = build_chat_session("telecom", llm, model="fake")

    answer = session.send("loop forever")

    assert answer
    assert not answer.startswith("Agent error: ")
    assert 1 <= len(llm.requests) <= MAX_TOOL_ROUNDS


def test_chat_cli_runs_mock_task_offline(monkeypatch: pytest.MonkeyPatch, repo_root: Path) -> None:
    """FR-I2: `careagent chat --domain mock --as-task ...` works end to end with
    scripted stdin and a FakeLLM behind the CLI."""
    monkeypatch.chdir(repo_root)
    llm = FakeLLM([say("Created the task for you.")])
    monkeypatch.setattr(cli, "_build_llm", lambda config: llm)

    result = runner.invoke(
        cli.app,
        ["chat", "--domain", "mock", "--as-task", "create_task_1"],
        input="Please create the task.\n/quit\n",
    )

    assert result.exit_code == 0
    assert "Task: create_task_1" in result.stdout
    assert "Cue card (you play the customer):" in result.stdout
    assert "> Created the task for you." in result.stdout
    assert "> " in result.stdout
    assert llm.remaining == 0


def test_chat_cli_rejects_unknown_domain_and_task(
    monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    """FR-I2: invalid domain and task ids exit 1 with a message on stderr."""
    monkeypatch.chdir(repo_root)
    monkeypatch.setattr(cli, "_build_llm", lambda config: FakeLLM([]))

    bad_domain = runner.invoke(cli.app, ["chat", "--domain", "frobnicate"])
    assert bad_domain.exit_code == 1
    assert "Unknown domain 'frobnicate'" in bad_domain.stderr
    assert "airline, retail, telecom, mock" in bad_domain.stderr

    bad_task = runner.invoke(
        cli.app,
        ["chat", "--domain", "mock", "--as-task", "no_such_task"],
        input="/quit\n",
    )
    assert bad_task.exit_code == 1
    assert "task 'no_such_task' was not found in domain 'mock'" in bad_task.stderr
