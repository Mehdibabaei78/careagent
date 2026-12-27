"""End-to-end tests for arbitrary OpenAI-compatible providers (base_url + key).

A real local HTTP server stands in for a provider. No external network or real
API key is used; the tests check the wire request and the full chat turn.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from careagent.adapters.llm_litellm import LiteLLMClient
from careagent.adapters.tau2.chat import build_chat_session
from careagent.config import load_config
from careagent.core.models import LLMRequest

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Read one order",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


class MockOpenAIHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible /chat/completions endpoint."""

    requests: ClassVar[list[dict[str, Any]]] = []
    replies: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(length))
        self.__class__.requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("authorization"),
                "body": body,
            }
        )
        reply = self.__class__.replies.pop(0)
        status = 200
        if isinstance(reply, dict) and "_status" in reply:
            status = int(reply["_status"])
            reply = reply.get("body", {})
        payload = json.dumps(reply).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


def _reply(
    content: str | None,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1,
        "model": "mock-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
    }


@pytest.fixture
def openai_server() -> Iterator[tuple[str, type[MockOpenAIHandler]]]:
    MockOpenAIHandler.requests = []
    MockOpenAIHandler.replies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1", MockOpenAIHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _provider_config(repo_root: Path, base_url: str) -> Any:
    return load_config(
        repo_root / "config" / "default.yaml",
        env={
            "LLM_BASE_URL": base_url,
            "LLM_API_KEY": "sk-mock-provider-key",
            "LLM_MODEL": "acme-fast-1",
        },
    )


def test_custom_base_url_chat_request_reaches_provider_and_parses_reply(
    repo_root: Path, openai_server: tuple[str, type[MockOpenAIHandler]]
) -> None:
    """LLM_BASE_URL/LLM_API_KEY/LLM_MODEL configure an OpenAI-compatible provider."""
    base_url, handler = openai_server
    handler.replies = [
        _reply(
            None,
            tool_calls=[
                {
                    "id": "call_mock_1",
                    "type": "function",
                    "function": {"name": "get_order", "arguments": '{"id": 1}'},
                }
            ],
            finish_reason="tool_calls",
        )
    ]
    config = _provider_config(repo_root, base_url)
    assert config.llm.base_url == base_url
    assert config.llm.api_key == "sk-mock-provider-key"
    assert config.llm.model == "acme-fast-1"
    assert "sk-mock-provider-key" not in config.model_dump_json()
    assert "sk-mock-provider-key" not in repr(config)

    client = LiteLLMClient.from_config(config.llm)
    request = LLMRequest(
        model="acme-fast-1",
        system_prompt="You are a careful agent.",
        messages=[{"role": "user", "content": "Where is my order?"}],
        tools=TOOLS,
        tool_choice="required",
        args={},
        session_id="s-openai-compat",
        step=1,
    )
    reply = client.complete(request)

    assert len(handler.requests) == 1
    sent = handler.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["authorization"] == "Bearer sk-mock-provider-key"
    assert sent["body"]["model"] == "acme-fast-1"
    assert sent["body"]["messages"][0] == {
        "role": "system",
        "content": "You are a careful agent.",
    }
    assert sent["body"]["messages"][1] == {"role": "user", "content": "Where is my order?"}
    assert sent["body"]["tools"] == TOOLS
    assert sent["body"]["tool_choice"] == "required"
    assert reply.content is None
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].name == "get_order"
    assert reply.tool_calls[0].arguments == '{"id": 1}'
    assert reply.usage.input_tokens == 9
    assert reply.usage.output_tokens == 4


def test_custom_base_url_full_chat_turn_with_mock_domain(
    repo_root: Path, openai_server: tuple[str, type[MockOpenAIHandler]]
) -> None:
    """A whole chat message reaches the custom provider and returns its answer."""
    base_url, handler = openai_server
    handler.replies = [_reply("Hello from the mock provider.")]
    config = _provider_config(repo_root, base_url)
    client = LiteLLMClient.from_config(config.llm)
    session = build_chat_session(
        "mock",
        client,
        model=config.llm.model or "",
        tool_choice=config.llm.tool_choice,
        llm_args=config.llm.args,
    )
    try:
        answer = session.send("Hello, I need help.")
    finally:
        session.close()

    assert answer == "Hello from the mock provider."
    assert len(handler.requests) == 1
    sent = handler.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["authorization"] == "Bearer sk-mock-provider-key"
    assert sent["body"]["model"] == "acme-fast-1"
    last = sent["body"]["messages"][-1]
    assert last["role"] == "user"
    assert "Hello, I need help." in last["content"]


def test_custom_base_url_falls_back_to_next_model_in_list(
    repo_root: Path, openai_server: tuple[str, type[MockOpenAIHandler]]
) -> None:
    """LLM_MODEL=a,b uses b when a fails; the provider receives both requests."""
    base_url, handler = openai_server
    handler.replies = [
        {
            "_status": 400,
            "body": {"error": {"message": "model a not loaded", "type": "invalid_request"}},
        },
        _reply("Hello from the backup model."),
    ]
    config = load_config(
        repo_root / "config" / "default.yaml",
        env={
            "LLM_BASE_URL": base_url,
            "LLM_API_KEY": "sk-mock-provider-key",
            "LLM_MODEL": "acme-primary, acme-backup",
        },
    )
    assert config.llm.model_candidates == ["acme-primary", "acme-backup"]
    client = LiteLLMClient.from_config(config.llm)
    session = build_chat_session(
        "mock",
        client,
        model=config.llm.model or "",
        tool_choice=config.llm.tool_choice,
        llm_args=config.llm.args,
    )
    try:
        answer = session.send("Hello")
    finally:
        session.close()

    assert answer == "Hello from the backup model."
    assert [request["body"]["model"] for request in handler.requests] == [
        "acme-primary",
        "acme-backup",
    ]
