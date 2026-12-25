"""Terminal chat loop for playing the customer against an agent (FR-I2).

The loop is environment-agnostic: a ``ChatSession`` supplies the intro, the
customer tool list and the tool runner, so the same loop works with a real
tau-bench environment and in offline tests.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable
from typing import Protocol

from careagent.core.errors import CareAgentError

PROMPT = "> "
QUIT_COMMANDS = ("/quit", "/exit")
HELP_TEXT = (
    "Commands:\n"
    "  /tools              list the customer's device tools\n"
    "  /do NAME key=value  run a customer tool\n"
    "  /help               show this help\n"
    "  /quit               leave the chat"
)


class ChatError(CareAgentError):
    """A chat command or customer tool could not be executed."""


class ChatSession(Protocol):
    """What the chat loop needs from an environment-backed session."""

    def intro(self) -> str: ...

    def list_tools(self) -> str: ...

    def run_tool(self, name: str, arguments: dict[str, str]) -> str: ...

    def send(self, text: str) -> str: ...


def parse_do(command: str) -> tuple[str, dict[str, str]]:
    """Parse ``/do NAME key=value ...`` into a tool name and string arguments."""
    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        raise ChatError(f"invalid /do command: {exc}") from exc
    if len(tokens) < 2 or tokens[0] != "/do":
        raise ChatError("usage: /do NAME [key=value ...]")
    arguments: dict[str, str] = {}
    for token in tokens[2:]:
        key, sep, value = token.partition("=")
        if not sep or not key:
            raise ChatError(f"invalid argument {token!r}: expected key=value")
        arguments[key] = value
    return tokens[1], arguments


def run_chat(
    session: ChatSession,
    *,
    read_line: Callable[[str], str | None],
    write: Callable[[str], None],
) -> None:
    """Drive one interactive session until the user quits or input ends."""
    write(session.intro())
    try:
        while True:
            line = read_line(PROMPT)
            if line is None:
                return
            text = line.strip()
            if not text:
                continue
            if text in QUIT_COMMANDS:
                return
            try:
                if text == "/help":
                    write(HELP_TEXT)
                elif text == "/tools":
                    write(session.list_tools())
                elif text == "/do" or text.startswith("/do "):
                    name, arguments = parse_do(text)
                    write(session.run_tool(name, arguments))
                elif text.startswith("/"):
                    write(f"unknown command {text.split()[0]!r}; type /help for commands")
                else:
                    write(session.send(text))
            except CareAgentError as exc:
                write(f"error: {exc}")
    finally:
        close = getattr(session, "close", None)
        if callable(close):
            close()
