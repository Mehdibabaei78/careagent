"""Unit tests for the environment-agnostic chat loop and ``/do`` parsing (FR-I2)."""

from __future__ import annotations

import re

import pytest

from careagent.chat import (
    HELP_TEXT,
    PROMPT,
    ChatError,
    parse_do,
    run_chat,
)


class FakeSession:
    """Records the calls the chat loop makes against a session."""

    def __init__(
        self,
        *,
        tools: str = "Customer tools:\n  check_status_bar()",
        tool_result: str = "Status Bar: OK",
        reply: str = "Agent reply",
        error: Exception | None = None,
    ) -> None:
        self.tools = tools
        self.tool_result = tool_result
        self.reply = reply
        self.error = error
        self.sent: list[str] = []
        self.tool_calls: list[tuple[str, dict[str, str]]] = []
        self.intro_calls = 0

    def intro(self) -> str:
        self.intro_calls += 1
        return "INTRO"

    def list_tools(self) -> str:
        if self.error is not None:
            raise self.error
        return self.tools

    def run_tool(self, name: str, arguments: dict[str, str]) -> str:
        if self.error is not None:
            raise self.error
        self.tool_calls.append((name, arguments))
        return self.tool_result

    def send(self, text: str) -> str:
        if self.error is not None:
            raise self.error
        self.sent.append(text)
        return self.reply


def _driver(session: FakeSession, lines: list[str | None]) -> tuple[list[str], list[str]]:
    """Run the loop over scripted lines; return displayed output and prompts."""
    remaining = list(lines)
    prompts: list[str] = []

    def read_line(prompt: str) -> str | None:
        prompts.append(prompt)
        return remaining.pop(0) if remaining else None

    written: list[str] = []
    run_chat(session, read_line=read_line, write=written.append)
    return written, prompts


def test_parse_do_parses_tool_name_and_string_arguments() -> None:
    """FR-I2: /do splits the tool name and key=value arguments."""
    assert parse_do("/do check_status_bar") == ("check_status_bar", {})
    assert parse_do("/do check_app_status app_name=facebook") == (
        "check_app_status",
        {"app_name": "facebook"},
    )
    assert parse_do('/do tool a=1 b="hello world" empty=') == (
        "tool",
        {"a": "1", "b": "hello world", "empty": ""},
    )
    assert parse_do("  /do   tool   x=y  ") == ("tool", {"x": "y"})


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("/do", "usage: /do NAME [key=value ...]"),
        ("/do tool bad", "invalid argument 'bad': expected key=value"),
        ("/do tool =value", "invalid argument '=value': expected key=value"),
        ('/do tool a="unterminated', "invalid /do command"),
        ("/tools", "usage: /do NAME [key=value ...]"),
    ],
)
def test_parse_do_rejects_malformed_commands(command: str, message: str) -> None:
    """FR-I2: malformed /do commands raise ChatError with a usage hint."""
    with pytest.raises(ChatError, match=re.escape(message)):
        parse_do(command)


def test_run_chat_prints_intro_help_tools_and_sends_plain_text() -> None:
    """FR-I2: the loop prints the intro, help, customer tools and forwards text."""
    session = FakeSession()
    written, prompts = _driver(session, ["/help", "/tools", "Hello there", "/quit"])

    assert written == ["INTRO", HELP_TEXT, session.tools, "Agent reply"]
    assert session.intro_calls == 1
    assert session.sent == ["Hello there"]
    assert session.tool_calls == []
    assert prompts == [PROMPT, PROMPT, PROMPT, PROMPT]
    assert all(prompt == "> " for prompt in prompts)
    assert "/do NAME key=value" in HELP_TEXT


def test_run_chat_runs_do_against_the_session() -> None:
    """FR-I2: /do NAME k=v calls the session tool with parsed arguments."""
    session = FakeSession(tool_result='{"status": "ok"}')
    written, _ = _driver(
        session, ["/do check_status_bar", "/do check_app_status app_name=facebook", "/exit"]
    )

    assert session.tool_calls == [
        ("check_status_bar", {}),
        ("check_app_status", {"app_name": "facebook"}),
    ]
    assert written == ["INTRO", '{"status": "ok"}', '{"status": "ok"}']


def test_run_chat_reports_errors_and_keeps_running() -> None:
    """FR-I2: tool, command and session errors are displayed without crashing."""
    session = FakeSession()
    written, _ = _driver(
        session,
        [
            "/frobnicate",
            "/do",
            "/do tool bad",
            "/do check_status_bar",
            "/quit",
        ],
    )

    assert written[0] == "INTRO"
    assert written[1] == "unknown command '/frobnicate'; type /help for commands"
    assert written[2] == "error: usage: /do NAME [key=value ...]"
    assert written[3] == "error: invalid argument 'bad': expected key=value"
    assert written[4] == "Status Bar: OK"
    assert session.tool_calls == [("check_status_bar", {})]


def test_run_chat_turns_session_errors_into_error_lines() -> None:
    """FR-I2: ChatError from a session is printed as an error line."""
    session = FakeSession(error=ChatError("unknown customer tool 'nope'"))
    written, _ = _driver(session, ["/tools", "/do nope", "hello", "/quit"])

    assert written == [
        "INTRO",
        "error: unknown customer tool 'nope'",
        "error: unknown customer tool 'nope'",
        "error: unknown customer tool 'nope'",
    ]


def test_run_chat_ignores_blank_lines_and_stops_on_eof() -> None:
    """FR-I2: blank input is skipped and end of input ends the loop cleanly."""
    session = FakeSession()
    written, prompts = _driver(session, ["", "   ", None, "never reached"])

    assert written == ["INTRO"]
    assert session.sent == []
    assert prompts == [PROMPT, PROMPT, PROMPT]


def test_run_chat_accepts_quit_and_exit() -> None:
    """FR-I2: /quit and /exit leave the chat without sending anything."""
    for command in ("/quit", "/exit"):
        session = FakeSession()
        written, prompts = _driver(session, [command, "never reached"])
        assert written == ["INTRO"]
        assert session.sent == []
        assert prompts == [PROMPT]


def test_run_chat_send_is_only_called_for_plain_text() -> None:
    """FR-I2: slash commands never get forwarded to the agent as chat text."""
    session = FakeSession()
    lines: list[str | None] = ["/help", "/tools", "/do x", "actual message", "/quit"]
    _driver(session, lines)
    assert session.sent == ["actual message"]


def test_read_line_type_is_used_for_every_prompt() -> None:
    """FR-I2: the loop reads exactly one line per iteration with the same prompt."""
    seen: list[str] = []

    def read_line(prompt: str) -> str | None:
        seen.append(prompt)
        return "/quit" if len(seen) > 1 else "hi"

    session = FakeSession()
    written: list[str] = []
    run_chat(session, read_line=read_line, write=written.append)

    assert seen == [PROMPT, PROMPT]
    assert written == ["INTRO", "Agent reply"]
