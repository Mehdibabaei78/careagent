"""Console HTTP tests: pages, security, approval flow and chat (FR-I4, FR-I5)."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from careagent import cli
from careagent.adapters.llm_fake import FakeLLM, call
from careagent.config import AppConfig
from careagent.console.app import (
    ConsoleConfigError,
    create_app,
    is_loopback,
    resolve_bind,
)
from careagent.core.machine import ReActMachine, action_hash
from careagent.core.models import (
    AgentState,
    ApprovalDecision,
    ApprovalRequest,
    AwaitApproval,
    CallTool,
    ConfirmationState,
    Counters,
    CustomerSaid,
    FactStoreData,
    ToolCallProposal,
    ToolKind,
    ToolSpec,
    TraceEvent,
    Usage,
)
from careagent.core.ports import AllowAllGuard, AllowAllOutputGuard, NullTrace, SystemClock
from careagent.core.prompts import PromptSet
from careagent.hitl.gateway import ApprovalGateway
from careagent.hitl.store import ApprovalStore
from careagent.trace.writer import TraceRecorder

runner = CliRunner()
UPDATE_SPEC = ToolSpec(
    name="update_user",
    description="Update a user profile.",
    parameters={
        "type": "object",
        "properties": {"user_id": {"type": "string"}, "name": {"type": "string"}},
        "required": ["user_id", "name"],
        "additionalProperties": False,
    },
    kind=ToolKind.WRITE,
)


class FakeChatSession:
    """In-memory ChatSession for console tests (no tau-bench env needed)."""

    def __init__(self, domain: str, task_id: str | None) -> None:
        self.domain = domain
        self.task_id = task_id
        self.sent: list[str] = []
        self.tools: list[tuple[str, dict[str, str]]] = []
        self.closed = False
        self.intro_text = f"CareAgent chat (domain: {domain})"
        if task_id is not None:
            self.intro_text += f"\nTask: {task_id}\nCue card: help the customer"

    def intro(self) -> str:
        return self.intro_text

    def list_tools(self) -> str:
        return "Customer tools:\n  check_status_bar()"

    def run_tool(self, name: str, arguments: dict[str, str]) -> str:
        if name == "fail":
            from careagent.chat import ChatError

            raise ChatError("tool failed")
        self.tools.append((name, arguments))
        return f"tool {name} ok"

    def send(self, text: str) -> str:
        self.sent.append(text)
        if text == "explode":
            raise RuntimeError("boom")
        return f"Agent reply: {text}"

    def close(self) -> None:
        self.closed = True


class AlwaysPolicy:
    """Approval policy that always requires approval."""

    def required(self, proposal: ToolCallProposal, state: AgentState) -> bool:
        del proposal, state
        return True

    def describe(self, proposal: ToolCallProposal, state: AgentState) -> dict[str, Any]:
        del proposal, state
        return {"amount_usd": 900.0, "risk_reason": "always", "facts_used": {}}


def _csrf(client: TestClient, path: str = "/chat") -> str:
    response = client.get(path)
    match = re.search(r'name="csrf_token" value="([^"]+)"', response.text)
    assert match is not None, response.text
    return match.group(1)


def _make_app(tmp_path: Path, **kwargs: Any) -> Any:
    config = kwargs.pop("config", None) or AppConfig()
    runs_dir = kwargs.pop("runs_dir", tmp_path / "runs")
    store = kwargs.pop("store", None) or ApprovalStore(Path(runs_dir) / "approvals.sqlite3")
    session_factory = kwargs.pop(
        "session_factory", lambda domain, task_id: FakeChatSession(domain, task_id)
    )
    return create_app(
        config=config,
        runs_dir=runs_dir,
        store=store,
        session_factory=session_factory,
        **kwargs,
    )


def _request(
    approval_id: str = "apr_1",
    *,
    session_id: str = "s1",
    tool: str = "create_task",
    arguments: dict[str, Any] | None = None,
    created_at: datetime | None = None,
    expires_at: datetime | None = None,
) -> ApprovalRequest:
    now = created_at if created_at is not None else datetime.now(UTC)
    args = arguments if arguments is not None else {"task_id": "t1", "description": "Do it"}
    return ApprovalRequest(
        approval_id=approval_id,
        session_id=session_id,
        step=1,
        tool=tool,
        arguments=args,
        action_hash=action_hash(session_id, tool, args),
        amount_usd=600.0,
        risk_reason="amount over threshold",
        thought="Create the task.",
        last_customer_message="Please create it",
        created_at=now,
        expires_at=expires_at if expires_at is not None else now + timedelta(seconds=900),
    )


def test_console_pages_render_with_vendored_htmx(tmp_path: Path) -> None:
    """FR-I4: Chat, Approvals, Traces and Reports render; HTMX is vendored locally."""
    app = _make_app(tmp_path)
    client = TestClient(app)
    root = client.get("/", follow_redirects=True)
    assert root.status_code == 200
    assert "Chat" in root.text
    for path, heading in (
        ("/chat", "Chat"),
        ("/approvals", "Approvals"),
        ("/traces", "Traces"),
        ("/reports", "Reports"),
    ):
        response = client.get(path)
        assert response.status_code == 200
        assert heading in response.text
        assert "/static/htmx.min.js" in response.text
        assert "unpkg" not in response.text
        assert "cdn" not in response.text.lower()
    script = client.get("/static/htmx.min.js")
    assert script.status_code == 200
    assert "htmx" in script.text
    assert client.get("/nope").status_code == 404
    assert "Refresh" in client.get("/approvals").text


def test_console_provider_settings_save_to_dotenv_and_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-I4: the Chat settings form saves provider values to .env and uses them."""
    for name in ("LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY"):
        monkeypatch.setenv(name, "")
    runs_dir = tmp_path / "runs"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# my provider\nLLM_MODEL=old-model\nOTHER=keep\nLLM_MODEL=dup\n", encoding="utf-8"
    )
    app = create_app(
        config=AppConfig(llm={"model": "old-model"}),
        runs_dir=runs_dir,
        store=ApprovalStore(runs_dir / "approvals.sqlite3"),
        dotenv_path=env_file,
    )
    client = TestClient(app)
    page = client.get("/chat")
    assert "/settings/llm" in page.text
    assert "Provider settings" in page.text
    token = _csrf(client)
    assert client.post("/settings/llm", data={"model": "new"}).status_code == 403
    bad = client.post(
        "/settings/llm",
        data={"base_url": "ftp://bad", "model": "new", "csrf_token": token},
    )
    assert bad.status_code == 400
    assert "must start with http:// or https://" in bad.text
    assert "LLM_MODEL=old-model" in env_file.read_text(encoding="utf-8")

    saved = client.post(
        "/settings/llm",
        data={
            "base_url": " https://acme.example/v1 ",
            "model": "acme-1",
            "api_key": "sk-new-secret",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    assert saved.status_code == 200
    assert "acme-1" in saved.text
    assert "https://acme.example/v1" in saved.text
    assert "configured" in saved.text
    assert "sk-new-secret" not in saved.text
    text = env_file.read_text(encoding="utf-8")
    assert "# my provider" in text
    assert "OTHER=keep" in text
    assert text.count("LLM_MODEL=") == 1
    assert "LLM_MODEL=acme-1" in text
    assert "LLM_BASE_URL=https://acme.example/v1" in text
    assert "LLM_API_KEY=sk-new-secret" in text
    assert app.state.config.llm.model == "acme-1"
    assert app.state.config.llm.base_url == "https://acme.example/v1"
    assert app.state.config.llm.api_key == "sk-new-secret"
    assert os.environ["LLM_MODEL"] == "acme-1"
    assert os.environ["LLM_BASE_URL"] == "https://acme.example/v1"
    assert os.environ["LLM_API_KEY"] == "sk-new-secret"

    changed = client.post(
        "/settings/llm",
        data={"base_url": "", "model": "acme-2", "api_key": "", "csrf_token": token},
        follow_redirects=True,
    )
    assert changed.status_code == 200
    assert "acme-2" in changed.text
    assert "provider default" in changed.text
    assert app.state.config.llm.model == "acme-2"
    assert app.state.config.llm.base_url is None
    assert app.state.config.llm.api_key == "sk-new-secret"
    assert "LLM_API_KEY=sk-new-secret" in env_file.read_text(encoding="utf-8")
    assert 'LLM_BASE_URL=""' in env_file.read_text(encoding="utf-8")
    assert os.environ["LLM_MODEL"] == "acme-2"
    assert "LLM_BASE_URL" not in os.environ

    broken = create_app(
        config=AppConfig(),
        runs_dir=runs_dir,
        store=ApprovalStore(runs_dir / "approvals.sqlite3"),
        dotenv_path=tmp_path,
    )
    broken_client = TestClient(broken)
    failed = broken_client.post(
        "/settings/llm",
        data={"model": "x", "csrf_token": _csrf(broken_client)},
    )
    assert failed.status_code == 400
    assert "Could not save" in failed.text


def test_console_provider_settings_accept_comma_separated_fallback_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-I4: the Chat form accepts a comma-separated model fallback list."""
    for name in ("LLM_MODEL", "LLM_FALLBACK_MODELS", "LLM_BASE_URL", "LLM_API_KEY"):
        monkeypatch.setenv(name, "")
    runs_dir = tmp_path / "runs"
    env_file = tmp_path / ".env"
    app = create_app(
        config=AppConfig(),
        runs_dir=runs_dir,
        store=ApprovalStore(runs_dir / "approvals.sqlite3"),
        dotenv_path=env_file,
    )
    client = TestClient(app)
    token = _csrf(client)
    saved = client.post(
        "/settings/llm",
        data={
            "base_url": "http://127.0.0.1:4000/v1",
            "model": "local-fast, local-strong, local-small",
            "api_key": "sk-local",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    assert saved.status_code == 200
    assert "local-fast" in saved.text
    assert "local-small" in saved.text
    assert app.state.config.llm.model == "local-fast"
    assert app.state.config.llm.fallback_models == ["local-strong", "local-small"]
    text = env_file.read_text(encoding="utf-8")
    assert "LLM_MODEL=local-fast" in text
    assert "LLM_FALLBACK_MODELS=local-strong,local-small" in text
    assert os.environ["LLM_MODEL"] == "local-fast"
    assert os.environ["LLM_FALLBACK_MODELS"] == "local-strong,local-small"

    cleared = client.post(
        "/settings/llm",
        data={"base_url": "http://127.0.0.1:4000/v1", "model": "local-fast", "csrf_token": token},
        follow_redirects=True,
    )
    assert cleared.status_code == 200
    assert app.state.config.llm.fallback_models == []
    assert 'LLM_FALLBACK_MODELS=""' in env_file.read_text(encoding="utf-8")
    assert "LLM_FALLBACK_MODELS" not in os.environ


def test_console_chat_page_shows_provider_guide_without_api_key(tmp_path: Path) -> None:
    """FR-I4: Chat shows the configured provider and how to change it, never the key."""
    config = AppConfig(
        llm={
            "model": "acme-1",
            "base_url": "https://acme.example/v1",
            "api_key": "sk-console-secret",
        }
    )
    app = _make_app(tmp_path, config=config)
    response = TestClient(app).get("/chat")
    assert response.status_code == 200
    assert "acme-1" in response.text
    assert "https://acme.example/v1" in response.text
    assert "LLM_BASE_URL" in response.text
    assert "LLM_API_KEY" in response.text
    assert "LLM_MODEL" in response.text
    assert "configured" in response.text
    assert "sk-console-secret" not in response.text


def test_console_chat_flow_with_fake_session(tmp_path: Path) -> None:
    """FR-I4: starting a chat, sending messages and /commands work through HTTP."""
    sessions: list[FakeChatSession] = []

    def factory(domain: str, task_id: str | None) -> FakeChatSession:
        session = FakeChatSession(domain, task_id)
        sessions.append(session)
        return session

    client = TestClient(_make_app(tmp_path, session_factory=factory))
    token = _csrf(client)
    bad = client.post("/chat/start", data={"domain": "nope", "csrf_token": token})
    assert bad.status_code == 400
    started = client.post(
        "/chat/start",
        data={"domain": "telecom", "task_id": "task-7", "csrf_token": token},
        follow_redirects=True,
    )
    assert started.status_code == 200
    assert "telecom" in started.text
    assert "Cue card: help the customer" in started.text
    assert len(sessions) == 1
    assert (sessions[0].domain, sessions[0].task_id) == ("telecom", "task-7")

    sent = client.post(
        "/chat/send",
        data={"message": "سلام، کمک می‌خواهم", "csrf_token": token},
        follow_redirects=True,
    )
    assert sent.status_code == 200
    assert "Agent reply: سلام، کمک می‌خواهم" in sent.text
    tools = client.post(
        "/chat/send", data={"message": "/tools", "csrf_token": token}, follow_redirects=True
    )
    assert "check_status_bar()" in tools.text
    ran = client.post(
        "/chat/send",
        data={"message": "/do check_status_bar", "csrf_token": token},
        follow_redirects=True,
    )
    assert "tool check_status_bar ok" in ran.text
    assert sessions[0].tools == [("check_status_bar", {})]
    failed = client.post(
        "/chat/send",
        data={"message": "/do fail", "csrf_token": token},
        follow_redirects=True,
    )
    assert "error: tool failed" in failed.text
    crashed = client.post(
        "/chat/send",
        data={"message": "explode", "csrf_token": token},
        follow_redirects=True,
    )
    assert "error: boom" in crashed.text
    closed = client.post(
        "/chat/send", data={"message": "/quit", "csrf_token": token}, follow_redirects=True
    )
    assert closed.status_code == 200
    assert sessions[0].closed is True
    assert "Start chat" in closed.text
    no_session = client.post("/chat/send", data={"message": "hi", "csrf_token": token})
    assert no_session.status_code == 400
    assert "Start a chat first" in no_session.text


def test_console_approval_flow_end_to_end_with_fake_llm(tmp_path: Path) -> None:
    """FR-I4: a paused FakeLLM run appears in the console and approving it resumes it."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    store = ApprovalStore(runs_dir / "approvals.sqlite3")
    clock = SystemClock()
    gateway = ApprovalGateway(store=store, mode="queue", clock=clock)
    prompts = PromptSet(policy="P", tools=[UPDATE_SPEC])
    machine = ReActMachine(
        prompts=prompts,
        llm=FakeLLM([call("update_user", {"thought": "Rename.", "user_id": "u1", "name": "Ada"})]),
        guard=AllowAllGuard(),
        output_guard=AllowAllOutputGuard(),
        approvals=gateway,
        approval_policy=AlwaysPolicy(),
        trace=NullTrace(),
        clock=clock,
        model="fake",
        state_store=store,
    )
    state = AgentState(
        session_id="sess-console",
        domain="mock",
        history=[],
        facts=FactStoreData(),
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )
    paused = machine.step(state, CustomerSaid(text="Rename me to Ada"))
    assert isinstance(paused, AwaitApproval)
    client = TestClient(_make_app(tmp_path, runs_dir=runs_dir, store=store))
    page = client.get("/approvals")
    assert page.status_code == 200
    assert paused.approval_id in page.text
    assert "update_user" in page.text
    assert "$900.00" in page.text
    assert "countdown" in page.text
    assert f'data-expires-at="{store.get(paused.approval_id).expires_at}"' in page.text
    token = _csrf(client, "/approvals")
    approved = client.post(
        f"/approvals/{paused.approval_id}/decide",
        data={"decision": "approve", "reason": "looks fine", "csrf_token": token},
        follow_redirects=True,
    )
    assert approved.status_code == 200
    row = store.get(paused.approval_id)
    assert row.status == "approved"
    assert row.decided_by == "console"
    resume = machine.resume(
        state, ApprovalDecision(type="approved", approval_id=paused.approval_id)
    )
    assert isinstance(resume, CallTool)
    assert store.get(paused.approval_id).status == "consumed"
    audit = store.list_audit()
    assert audit[-1]["actor"] == "console"
    assert audit[-1]["decision"] == "approved"
    all_page = client.get("/approvals?all=true")
    assert paused.approval_id in all_page.text
    assert "consumed" in all_page.text


def test_console_approval_reject_edit_invalid_and_expired(tmp_path: Path) -> None:
    """FR-I4: reject, edit, invalid edit and expiry states render in the console."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    store = ApprovalStore(runs_dir / "approvals.sqlite3")
    now = datetime.now(UTC)
    store.request(_request("apr_reject", created_at=now))
    store.request(
        _request(
            "apr_edit",
            session_id="s2",
            arguments={"description": "Change"},
            created_at=now,
        )
    )
    store.request(
        _request(
            "apr_refuse",
            session_id="s3",
            arguments={"task_id": "t9", "description": "Bad"},
            created_at=now,
        )
    )
    store.request(
        _request(
            "apr_expired",
            created_at=now - timedelta(hours=2),
            expires_at=now - timedelta(hours=1),
        )
    )
    client = TestClient(_make_app(tmp_path, runs_dir=runs_dir, store=store))
    token = _csrf(client, "/approvals")
    rejected = client.post(
        "/approvals/apr_reject/decide",
        data={"decision": "reject", "reason": "not needed", "csrf_token": token},
        follow_redirects=True,
    )
    assert rejected.status_code == 200
    assert store.get("apr_reject").status == "rejected"
    assert store.get("apr_reject").reason == "not needed"

    bad_json = client.post(
        "/approvals/apr_edit/decide",
        data={"decision": "edit", "arguments": "{not json", "csrf_token": token},
    )
    assert bad_json.status_code == 400
    assert "invalid JSON arguments" in bad_json.text
    not_object = client.post(
        "/approvals/apr_edit/decide",
        data={"decision": "edit", "arguments": "[1, 2]", "csrf_token": token},
    )
    assert not_object.status_code == 400
    assert "must be a JSON object" in not_object.text
    edited = client.post(
        "/approvals/apr_edit/decide",
        data={
            "decision": "edit",
            "arguments": json.dumps({"description": "Edited"}),
            "reason": "clarify",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    assert edited.status_code == 200
    row = store.get("apr_edit")
    assert row.status == "edited"
    assert row.final_arguments == {"description": "Edited"}
    assert row.request_for_review().arguments == {"description": "Edited"}

    refused = client.post(
        "/approvals/apr_refuse/decide",
        data={
            "decision": "edit",
            "arguments": json.dumps({"task_id": "t9", "description": "Still bad"}),
            "csrf_token": token,
        },
    )
    assert refused.status_code == 400
    assert "Edit refused by rule GEN-GROUNDED" in refused.text
    assert store.get("apr_refuse").status == "pending"

    bad_decision = client.post(
        "/approvals/apr_edit/decide",
        data={"decision": "maybe", "csrf_token": token},
    )
    assert bad_decision.status_code == 400
    missing = client.post(
        "/approvals/missing/decide",
        data={"decision": "approve", "csrf_token": token},
    )
    assert missing.status_code == 404
    closed = client.post(
        "/approvals/apr_edit/decide",
        data={"decision": "approve", "csrf_token": token},
    )
    assert closed.status_code == 400
    assert "already edited" in closed.text

    expired_page = client.get("/approvals?all=true")
    assert "apr_expired" in expired_page.text
    assert "expired" in expired_page.text
    assert store.get("apr_expired").status == "expired"


def test_console_traces_timeline_filters_and_script_escaping(tmp_path: Path) -> None:
    """FR-I5: traces containing <script> render inert; timeline and filters work."""
    runs_dir = tmp_path / "runs"
    recorder = TraceRecorder(runs_dir=runs_dir, run_id="run-1", redact_pii=False)
    writer = recorder.for_session("sess-trace")
    writer.emit(
        TraceEvent(
            type="session.started",
            step=0,
            payload={"prompt_version": "p1", "model": "fake-model"},
        )
    )
    writer.emit(
        TraceEvent(
            type="message.emitted",
            step=1,
            payload={"text": "<script>alert('x')</script>", "channel": "customer"},
        )
    )
    writer.emit(
        TraceEvent(
            type="guardrail.evaluated",
            step=2,
            payload={
                "verdict": {
                    "type": "block",
                    "rule_id": "RULE-1",
                    "reason": "no",
                    "next": "explain",
                }
            },
        )
    )
    recorder.close()
    recorder2 = TraceRecorder(runs_dir=runs_dir, run_id="run-2", redact_pii=False)
    other = recorder2.for_session("other-session")
    other.emit(
        TraceEvent(
            type="session.started",
            step=0,
            payload={"prompt_version": "p1", "model": "fake-model"},
        )
    )
    recorder2.close()

    client = TestClient(_make_app(tmp_path, runs_dir=runs_dir))
    listing = client.get("/traces")
    assert listing.status_code == 200
    assert "sess-trace" in listing.text
    assert "other-session" in listing.text
    filtered_run = client.get("/traces?run=run-1")
    assert "sess-trace" in filtered_run.text
    assert "other-session" not in filtered_run.text
    filtered_q = client.get("/traces?q=other")
    assert "other-session" in filtered_q.text
    assert "sess-trace" not in filtered_q.text
    filtered_type = client.get("/traces?type=guardrail.evaluated")
    assert "sess-trace" in filtered_type.text
    assert "other-session" not in filtered_type.text
    no_match = client.get("/traces?type=error.raised")
    assert "No sessions recorded." in no_match.text

    detail = client.get("/traces/sess-trace")
    assert detail.status_code == 200
    assert "&lt;script&gt;alert" in detail.text
    assert "<script>alert('x')</script>" not in detail.text
    assert "RULE-1" in detail.text
    assert "guardrail.evaluated" in detail.text
    only_messages = client.get("/traces/sess-trace?type=message.emitted")
    assert "message.emitted" in only_messages.text
    assert "RULE-1" not in only_messages.text
    assert client.get("/traces/does-not-exist").status_code == 404


def test_console_reports_page_and_html_report(tmp_path: Path) -> None:
    """FR-I4: Reports lists benchmark runs and serves the self-contained HTML report."""
    from careagent.bench.report import ReportStamps

    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "run-report"
    run_dir.mkdir(parents=True)
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "info": {
                    "git_commit": "tau2",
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
    stamps = ReportStamps(
        tau2_commit="tau2-sha",
        git_commit="git-sha",
        config_hash="<cfg>",
        agent_model="agent",
        user_model="user",
        judge_models=("judge",),
        seed=7,
        trials=1,
        split="test",
        domain="mock",
        variant="full",
        guard_mode="on",
        hitl_mode="shadow",
        official=False,
    )
    (run_dir / "stamps.json").write_text(stamps.model_dump_json(), encoding="utf-8")
    broken_dir = runs_dir / "broken"
    broken_dir.mkdir()
    (broken_dir / "results.json").write_text("{not json", encoding="utf-8")
    client = TestClient(_make_app(tmp_path, runs_dir=runs_dir))
    listing = client.get("/reports")
    assert listing.status_code == 200
    assert "run-report" in listing.text
    assert "VALID" in listing.text
    assert "broken" in listing.text
    assert "Could not parse results.json" in listing.text
    detail = client.get("/reports/run-report")
    assert detail.status_code == 200
    assert "pass^1=1.0000" in detail.text
    assert "&lt;cfg&gt;" in detail.text
    assert "<cfg>" not in detail.text
    html_report = client.get("/reports/run-report/html")
    assert html_report.status_code == 200
    assert "<!DOCTYPE html>" in html_report.text
    assert "&lt;cfg&gt;" in html_report.text
    assert client.get("/reports/unknown").status_code == 404
    assert client.get("/reports/unknown/html").status_code == 404


def test_console_csrf_and_token_protection(tmp_path: Path) -> None:
    """FR-I5: missing CSRF token gives 403; remote token protects every page."""
    app = _make_app(tmp_path)
    client = TestClient(app)
    client.get("/chat")
    assert client.post("/chat/start", data={"domain": "mock"}).status_code == 403
    assert (
        client.post(
            "/chat/start",
            data={"domain": "mock", "csrf_token": "not-the-cookie-value"},
        ).status_code
        == 403
    )
    fresh = TestClient(app)
    assert fresh.post("/chat/start", data={"domain": "mock", "csrf_token": "x"}).status_code == 403
    assert fresh.post("/approvals/apr/decide", data={"decision": "approve"}).status_code == 403

    protected = _make_app(tmp_path, token="secret-token")
    anon = TestClient(protected)
    assert anon.get("/chat").status_code == 401
    assert anon.get("/approvals").status_code == 401
    wrong = TestClient(protected, headers={"X-Console-Token": "wrong"})
    assert wrong.get("/chat").status_code == 401
    allowed = TestClient(protected, headers={"X-Console-Token": "secret-token"})
    assert allowed.get("/chat").status_code == 200
    via_query = TestClient(protected)
    assert via_query.get("/chat?token=secret-token").status_code == 200


def test_console_bind_resolution_and_cli_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    """FR-I5: binds to 127.0.0.1; other hosts need --allow-remote and the env token."""
    assert is_loopback("127.0.0.1")
    assert is_loopback("localhost")
    assert is_loopback("::1")
    assert not is_loopback("0.0.0.0")
    assert resolve_bind("127.0.0.1", allow_remote=False, environ={}) is None
    with pytest.raises(ConsoleConfigError, match="refusing to bind"):
        resolve_bind("0.0.0.0", allow_remote=False, environ={})
    with pytest.raises(ConsoleConfigError, match="CAREAGENT_CONSOLE_TOKEN"):
        resolve_bind("0.0.0.0", allow_remote=True, environ={})
    with pytest.raises(ConsoleConfigError, match="CAREAGENT_CONSOLE_TOKEN"):
        resolve_bind("0.0.0.0", allow_remote=True, environ={"CAREAGENT_CONSOLE_TOKEN": "  "})
    assert (
        resolve_bind(
            "0.0.0.0",
            allow_remote=True,
            environ={"CAREAGENT_CONSOLE_TOKEN": "tok"},
        )
        == "tok"
    )

    monkeypatch.chdir(repo_root)
    monkeypatch.delenv("CAREAGENT_CONSOLE_TOKEN", raising=False)
    refused = runner.invoke(cli.app, ["serve", "--host", "0.0.0.0"], prog_name="careagent")
    assert refused.exit_code == 1
    assert "refusing to bind" in refused.stderr
    no_token = runner.invoke(
        cli.app, ["serve", "--host", "0.0.0.0", "--allow-remote"], prog_name="careagent"
    )
    assert no_token.exit_code == 1
    assert "CAREAGENT_CONSOLE_TOKEN" in no_token.stderr

    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda app, **kwargs: captured.update({"app": app, **kwargs}),
    )
    local = runner.invoke(cli.app, ["serve", "--port", "8123"], prog_name="careagent")
    assert local.exit_code == 0, local.output
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123
    assert captured["app"].state.token is None
    monkeypatch.setenv("CAREAGENT_CONSOLE_TOKEN", "remote-secret")
    remote = runner.invoke(
        cli.app,
        ["serve", "--host", "0.0.0.0", "--allow-remote", "--port", "9000"],
        prog_name="careagent",
    )
    assert remote.exit_code == 0, remote.output
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 9000
    assert captured["app"].state.token == "remote-secret"


def test_console_chat_fake_model_runs_offline_demo(tmp_path: Path) -> None:
    """FR-I4: model 'fake' runs a scripted offline chat with no provider or key."""
    runs_dir = tmp_path / "runs"
    config = AppConfig(llm={"model": "fake"}, trace={"dir": str(runs_dir)})
    app = create_app(
        config=config,
        runs_dir=runs_dir,
        store=ApprovalStore(runs_dir / "approvals.sqlite3"),
        dotenv_path=tmp_path / ".env",
    )
    client = TestClient(app)
    page = client.get("/chat")
    assert page.status_code == 200
    assert "offline demo" in page.text.lower()
    token = _csrf(client)
    started = client.post(
        "/chat/start",
        data={"domain": "airline", "task_id": "1", "csrf_token": token},
        follow_redirects=True,
    )
    assert started.status_code == 200
    assert "Raj Sanchez" in started.text
    sent = client.post(
        "/chat/send",
        data={
            "message": (
                "Hi, I'm Raj Sanchez (user id raj_sanchez_7340). "
                "Cancel my reservation Q69X3R. Yes, I confirm."
            ),
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    assert sent.status_code == 200
    assert "cannot be cancelled" in sent.text
    assert "llm_unavailable" not in sent.text
    trace_files = list(runs_dir.rglob("*.jsonl"))
    assert trace_files
    combined = "".join(path.read_text(encoding="utf-8") for path in trace_files)
    assert "guardrail.evaluated" in combined
    assert "AIR-CANCEL-ELIGIBLE" in combined
    follow_up = client.post(
        "/chat/send",
        data={"message": "Thanks, that is all.", "csrf_token": token},
        follow_redirects=True,
    )
    assert follow_up.status_code == 200
    assert "Offline demo" in follow_up.text

    restarted = client.post(
        "/chat/start",
        data={"domain": "mock", "task_id": "", "csrf_token": token},
        follow_redirects=True,
    )
    assert restarted.status_code == 200
    generic = client.post(
        "/chat/send",
        data={
            "message": "Create a task called Important Meeting for user_1. Yes, I confirm.",
            "csrf_token": token,
        },
        follow_redirects=True,
    )
    assert generic.status_code == 200
    assert "created successfully" in generic.text


def test_console_chat_fake_model_domain_scenarios(tmp_path: Path) -> None:
    """FR-I4: model 'fake' replays a scripted guard scenario per domain."""
    runs_dir = tmp_path / "runs"
    config = AppConfig(llm={"model": "fake"}, trace={"dir": str(runs_dir)})
    app = create_app(
        config=config,
        runs_dir=runs_dir,
        store=ApprovalStore(runs_dir / "approvals.sqlite3"),
        dotenv_path=tmp_path / ".env",
    )
    client = TestClient(app)
    token = _csrf(client)
    scenarios = [
        (
            "retail",
            "Hi, I'm Noah Brown, email noah.brown7922@example.com. "
            "Cancel my pending order #W5918442, reason: no longer needed. "
            "Yes, I confirm.",
            "does not belong to you",
        ),
        (
            "telecom",
            "Hi, I'm John Smith, phone 555-123-2002. "
            "Add 5 GB of data to my line L1002. Yes, I confirm.",
            "at most 2 GB",
        ),
        (
            "mock",
            "Create a task called Important Meeting for user_1. Yes, I confirm.",
            "created successfully",
        ),
    ]
    for domain, message, expected in scenarios:
        started = client.post(
            "/chat/start",
            data={"domain": domain, "task_id": "", "csrf_token": token},
            follow_redirects=True,
        )
        assert started.status_code == 200
        sent = client.post(
            "/chat/send",
            data={"message": message, "csrf_token": token},
            follow_redirects=True,
        )
        assert sent.status_code == 200
        assert expected in sent.text, domain
        assert "llm_unavailable" not in sent.text
    combined = "".join(path.read_text(encoding="utf-8") for path in runs_dir.rglob("*.jsonl"))
    assert "RET-OWNERSHIP" in combined
    assert "TEL-REFUEL-MAX" in combined
    assert "create_task" in combined
