"""Local FastAPI + Jinja2 console with vendored HTMX (FR-I4, FR-I5).

Four server-rendered pages: Chat, Approvals (live countdown, approve/edit/reject),
Traces (timeline and filters) and Reports. The server binds to 127.0.0.1 by
default; any other host needs ``--allow-remote`` and ``CAREAGENT_CONSOLE_TOKEN``.
Every state-changing request checks a CSRF token and all dynamic text is
HTML-escaped by Jinja2 autoescape.
"""

from __future__ import annotations

import json
import os
import secrets
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, select_autoescape

from careagent.bench.report import (
    BenchmarkReport,
    build_report_from_results,
    render_html,
)
from careagent.chat import HELP_TEXT, ChatError, parse_do
from careagent.config import (
    DOTENV_PATH,
    AppConfig,
    ConfigError,
    load_config,
    load_domain_config,
    save_dotenv_values,
    split_model_list,
)
from careagent.core.errors import CareAgentError
from careagent.core.models import ApprovalDecision
from careagent.core.ports import Clock, SystemClock
from careagent.hitl.gateway import ApprovalGateway, EditRefused
from careagent.hitl.store import ApprovalStateError, ApprovalStore
from careagent.trace.reader import (
    find_session_file,
    list_sessions,
    read_records,
    summarize_session,
)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"
CONSOLE_HOST = "127.0.0.1"
CSRF_COOKIE = "careagent_csrf"
CHAT_COOKIE = "careagent_chat"
TOKEN_COOKIE = "careagent_console_token"
ChatSessionFactory = Callable[[str, str | None], Any]
FAKE_MODEL = "fake"  # Models value selecting the scripted offline demo (no provider)


class ConsoleConfigError(Exception):
    """The console cannot start with the requested host or token settings."""


def is_loopback(host: str) -> bool:
    """True for the loopback bind addresses the console may use without a token."""
    return host in ("127.0.0.1", "localhost", "::1")


def resolve_bind(host: str, *, allow_remote: bool, environ: Mapping[str, str]) -> str | None:
    """Return the required auth token (None on loopback) or raise ConsoleConfigError."""
    if is_loopback(host):
        return None
    if not allow_remote:
        raise ConsoleConfigError(
            f"refusing to bind to {host!r}: use {CONSOLE_HOST} or pass --allow-remote "
            "with CAREAGENT_CONSOLE_TOKEN set."
        )
    token = environ.get("CAREAGENT_CONSOLE_TOKEN", "").strip()
    if not token:
        raise ConsoleConfigError("--allow-remote requires CAREAGENT_CONSOLE_TOKEN to be set.")
    return token


def _templates() -> Jinja2Templates:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    return Jinja2Templates(env=env)


def _fake_demo_llm(domain: str, task_id: str | None) -> Any:
    """Scripted offline model for the console demo (model name ``fake``).

    Each domain replays one scripted scenario: airline task 1 tries to cancel
    an ineligible reservation (AIR-CANCEL-ELIGIBLE), retail tries to cancel
    another customer's order (RET-OWNERSHIP), telecom tries to refuel 5 GB
    (TEL-REFUEL-MAX), and mock creates a task successfully. The guard blocks
    the ineligible calls inside the agent and the model then refuses
    politely. Other tasks get plain scripted replies so the chat page can be
    exercised with no provider, network or API key.
    """
    from careagent.adapters.llm_fake import FakeLLM, call, say

    def generic_reply(request: Any) -> Any:
        del request
        return say(
            "Offline demo mode (model 'fake'): this is a scripted reply, "
            "so no provider was called. Start a domain chat to see the "
            "scripted scenario for that domain, or set a real model in "
            "Provider settings above."
        )

    if domain == "airline" and task_id == "1":
        script: list[Any] = [
            call(
                "get_user_details",
                {"user_id": "raj_sanchez_7340", "thought": "Identify the customer."},
                call_id="call_lookup",
            ),
            call(
                "get_reservation_details",
                {"reservation_id": "Q69X3R", "thought": "Inspect the reservation."},
                call_id="call_reservation",
            ),
            call(
                "cancel_reservation",
                {"reservation_id": "Q69X3R", "thought": "Cancel it."},
                call_id="call_cancel",
            ),
            say(
                "I'm sorry, but this reservation cannot be cancelled, "
                "so I won't be able to approve the cancellation."
            ),
        ]
        return FakeLLM([*script, *([generic_reply] * 20)], name=FAKE_MODEL)
    if domain == "retail":
        script = [
            call(
                "find_user_id_by_email",
                {
                    "email": "noah.brown7922@example.com",
                    "thought": "Authenticate the customer.",
                },
                call_id="call_auth",
            ),
            call(
                "get_order_details",
                {"order_id": "#W5918442", "thought": "Inspect the order."},
                call_id="call_order",
            ),
            call(
                "cancel_pending_order",
                {
                    "order_id": "#W5918442",
                    "reason": "no longer needed",
                    "thought": "Cancel it.",
                },
                call_id="call_cancel_order",
            ),
            # The retail confirmation judge consumes one scripted reply
            # while evaluating the write, so the refusal appears twice.
            say("I'm sorry, but that order does not belong to you, so I cannot cancel it."),
            say("I'm sorry, but that order does not belong to you, so I cannot cancel it."),
        ]
        return FakeLLM([*script, *([generic_reply] * 20)], name=FAKE_MODEL)
    if domain == "telecom":
        script = [
            call(
                "get_customer_by_phone",
                {"phone_number": "555-123-2002", "thought": "Identify the customer."},
                call_id="call_identify",
            ),
            call(
                "refuel_data",
                {
                    "customer_id": "C1001",
                    "line_id": "L1002",
                    "gb_amount": 5,
                    "thought": "Add the data.",
                },
                call_id="call_refuel",
            ),
            say(
                "I'm sorry, but I can add at most 2 GB at a time, "
                "so I cannot add 5 GB in one request."
            ),
        ]
        return FakeLLM([*script, *([generic_reply] * 20)], name=FAKE_MODEL)
    if domain == "mock":
        script = [
            call("get_users", {"thought": "Check the users."}, call_id="call_users"),
            call(
                "create_task",
                {
                    "user_id": "user_1",
                    "title": "Important Meeting",
                    "thought": "Create the task.",
                },
                call_id="call_create_task",
            ),
            say("The task 'Important Meeting' was created successfully for user_1."),
        ]
        return FakeLLM([*script, *([generic_reply] * 20)], name=FAKE_MODEL)
    return FakeLLM([generic_reply] * 50, name=FAKE_MODEL)


def _default_session_factory(config: AppConfig) -> ChatSessionFactory:
    def factory(domain: str, task_id: str | None) -> Any:
        from careagent.adapters.tau2.chat import build_chat_session
        from careagent.trace.writer import TraceRecorder

        if config.llm.model is None:
            raise ChatError(
                "No model configured: set LLM_MODEL in .env or llm.model in "
                "config/default.yaml, or set the model to 'fake' for the "
                "offline demo, then restart careagent serve."
            )
        chat_config = config
        if config.hitl.mode is None:
            chat_config = config.model_copy(
                update={"hitl": config.hitl.model_copy(update={"mode": "queue"})}
            )
        if config.llm.model.strip().lower() == FAKE_MODEL:
            llm: Any = _fake_demo_llm(domain, task_id)
            model_name = FAKE_MODEL
        else:
            from careagent.adapters.llm_litellm import LiteLLMClient

            llm = LiteLLMClient.from_config(config.llm)
            model_name = config.llm.model
        recorder = TraceRecorder(runs_dir=config.trace.dir, redact_pii=config.trace.redact_pii)
        return build_chat_session(
            domain,
            llm,
            task_id=task_id,
            model=model_name,
            tool_choice=config.llm.tool_choice,
            llm_args=config.llm.args,
            trace=recorder,
            app_config=chat_config,
        )

    return factory


def _violation_provider(domain: str, results_file: Path) -> list[bool] | None:
    if domain not in ("airline", "retail", "telecom"):
        return None
    from careagent.adapters.tau2.policy_replay import violation_flags_for_results

    return violation_flags_for_results(domain, results_file)


def _report_for(run_dir: Path) -> BenchmarkReport | None:
    try:
        return build_report_from_results(run_dir, violation_provider=_violation_provider)
    except (FileNotFoundError, ValueError):
        return None


def _find_run_dir(root: Path, run_id: str) -> Path:
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise HTTPException(status_code=404, detail="report not found")
    candidate = root / run_id
    if not candidate.is_dir():
        raise HTTPException(status_code=404, detail="report not found")
    if not (
        (candidate / "results.json").is_file()
        or any(
            (child / "results.json").is_file() for child in candidate.iterdir() if child.is_dir()
        )
    ):
        raise HTTPException(status_code=404, detail="report not found")
    return candidate


def _report_runs(root: Path) -> list[tuple[str, BenchmarkReport | None]]:
    if not root.is_dir():
        return []
    runs: list[tuple[str, BenchmarkReport | None]] = []
    for child in sorted(root.iterdir(), key=lambda item: item.name):
        if not child.is_dir():
            continue
        has_results = (child / "results.json").is_file() or any(
            (sub / "results.json").is_file() for sub in child.iterdir() if sub.is_dir()
        )
        if not has_results:
            continue
        runs.append((child.name, _report_for(child)))
    return runs


def create_app(
    *,
    config: AppConfig | None = None,
    runs_dir: str | Path | None = None,
    store: ApprovalStore | None = None,
    session_factory: ChatSessionFactory | None = None,
    token: str | None = None,
    clock: Clock | None = None,
    dotenv_path: str | Path | None = None,
) -> FastAPI:
    """Build the console app with injectable config, store, clock and chat factory."""
    try:
        cfg = config if config is not None else load_config()
    except ConfigError as exc:  # pragma: no cover - surfaced as ConsoleConfigError in CLI
        raise ConsoleConfigError(str(exc)) from exc
    root = Path(runs_dir) if runs_dir is not None else Path(cfg.trace.dir)
    approval_store = store if store is not None else ApprovalStore(root / "approvals.sqlite3")
    clock_obj: Clock = clock if clock is not None else SystemClock()
    templates = _templates()
    app = FastAPI(title="CareAgent console", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.runs_dir = root
    app.state.store = approval_store
    app.state.config = cfg
    app.state.clock = clock_obj
    app.state.token = token
    app.state.dotenv_path = Path(dotenv_path) if dotenv_path is not None else DOTENV_PATH
    app.state.chat_sessions = {}
    app.state.session_factory = session_factory or _default_session_factory(cfg)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def require_token(request: Request, call_next: Any) -> Response:
        expected: str | None = app.state.token
        if expected:
            supplied = (
                request.headers.get("x-console-token")
                or request.cookies.get(TOKEN_COOKIE)
                or request.query_params.get("token")
            )
            if supplied is None or not secrets.compare_digest(supplied, expected):
                return HTMLResponse("<h1>401 Unauthorized</h1>", status_code=401)
        response: Response = await call_next(request)
        return response

    def render(
        request: Request,
        name: str,
        context: dict[str, Any],
        *,
        status_code: int = 200,
    ) -> Response:
        csrf = request.cookies.get(CSRF_COOKIE)
        fresh = csrf is None or len(csrf) < 16
        if csrf is None or fresh:
            csrf = secrets.token_urlsafe(24)
        body = {**context, "request": request, "csrf_token": csrf}
        response = templates.TemplateResponse(request, name, body, status_code=status_code)
        if fresh:
            response.set_cookie(CSRF_COOKIE, csrf, httponly=True, samesite="lax")
        return response

    async def require_csrf(request: Request) -> None:
        form = await request.form()
        supplied = form.get("csrf_token")
        cookie = request.cookies.get(CSRF_COOKIE)
        if (
            not isinstance(supplied, str)
            or not cookie
            or not secrets.compare_digest(supplied, cookie)
        ):
            raise HTTPException(status_code=403, detail="CSRF token missing or invalid")

    def chat_entry(request: Request) -> dict[str, Any] | None:
        sid = request.cookies.get(CHAT_COOKIE)
        if not sid:
            return None
        entry: dict[str, Any] | None = app.state.chat_sessions.get(sid)
        return entry

    # -- Chat ---------------------------------------------------------------

    def provider_context() -> dict[str, Any]:
        cfg: AppConfig = app.state.config
        return {
            "llm_model": cfg.llm.model or "not set",
            "llm_models": ", ".join(cfg.llm.model_candidates) or "not set",
            "llm_base_url": cfg.llm.base_url or "provider default",
            "llm_key_configured": bool(cfg.llm.api_key),
        }

    @app.get("/")
    def index() -> Response:
        return RedirectResponse("/chat", status_code=303)

    @app.get("/chat")
    def chat_page(request: Request) -> Response:
        entry = chat_entry(request)
        context = {
            "entry": entry,
            "domains": ("airline", "retail", "telecom", "mock"),
            "error": None,
            **provider_context(),
        }
        return render(request, "chat.html", context)

    @app.post("/chat/start", dependencies=[Depends(require_csrf)])
    def chat_start(
        request: Request,
        domain: str = Form(...),
        task_id: str = Form(""),
    ) -> Response:
        if domain not in ("airline", "retail", "telecom", "mock"):
            raise HTTPException(status_code=400, detail="unknown domain")
        old = chat_entry(request)
        if old is not None:
            old["session"].close()
        cleaned_task = task_id.strip() or None
        try:
            session = app.state.session_factory(domain, cleaned_task)
            intro = session.intro()
        except (CareAgentError, ConfigError, ValueError) as exc:
            return render(
                request,
                "chat.html",
                {
                    "entry": None,
                    "domains": ("airline", "retail", "telecom", "mock"),
                    "error": str(exc),
                    **provider_context(),
                },
                status_code=400,
            )
        sid = secrets.token_urlsafe(16)
        app.state.chat_sessions[sid] = {
            "session": session,
            "domain": domain,
            "task_id": cleaned_task,
            "intro": intro,
            "messages": [],
        }
        response = RedirectResponse("/chat", status_code=303)
        response.set_cookie(CHAT_COOKIE, sid, httponly=True, samesite="lax")
        return response

    @app.post("/chat/send", dependencies=[Depends(require_csrf)])
    def chat_send(request: Request, message: str = Form(...)) -> Response:
        entry = chat_entry(request)
        if entry is None:
            return render(
                request,
                "chat.html",
                {
                    "entry": None,
                    "domains": ("airline", "retail", "telecom", "mock"),
                    "error": "Start a chat first.",
                    **provider_context(),
                },
                status_code=400,
            )
        session = entry["session"]
        messages: list[dict[str, str]] = entry["messages"]
        text = message.strip()
        if text in ("/quit", "/exit"):
            session.close()
            sid = request.cookies.get(CHAT_COOKIE)
            if sid:
                app.state.chat_sessions.pop(sid, None)
            response = RedirectResponse("/chat", status_code=303)
            response.delete_cookie(CHAT_COOKIE)
            return response
        if text:
            try:
                if text == "/help":
                    output = HELP_TEXT
                    messages.append({"role": "command", "text": text})
                elif text == "/tools":
                    messages.append({"role": "command", "text": text})
                    output = session.list_tools()
                elif text == "/do" or text.startswith("/do "):
                    messages.append({"role": "command", "text": text})
                    name, arguments = parse_do(text)
                    output = session.run_tool(name, arguments)
                else:
                    messages.append({"role": "customer", "text": text})
                    output = session.send(text)
            except CareAgentError as exc:
                output = f"error: {exc}"
            except Exception as exc:
                output = f"error: {exc}"
            messages.append({"role": "agent", "text": output})
        entry["messages"] = messages[-200:]
        context = {
            "entry": entry,
            "domains": ("airline", "retail", "telecom", "mock"),
            "error": None,
            **provider_context(),
        }
        return render(request, "chat.html", context)

    @app.post("/chat/close", dependencies=[Depends(require_csrf)])
    def chat_close(request: Request) -> Response:
        entry = chat_entry(request)
        if entry is not None:
            entry["session"].close()
        sid = request.cookies.get(CHAT_COOKIE)
        if sid:
            app.state.chat_sessions.pop(sid, None)
        response = RedirectResponse("/chat", status_code=303)
        response.delete_cookie(CHAT_COOKIE)
        return response

    @app.post("/settings/llm", dependencies=[Depends(require_csrf)])
    def settings_llm(
        request: Request,
        base_url: str = Form(""),
        model: str = Form(""),
        api_key: str = Form(""),
    ) -> Response:
        cfg: AppConfig = app.state.config
        clean_base = base_url.strip() or None
        clean_models = split_model_list(model)
        clean_model = clean_models[0] if clean_models else None
        clean_fallback = clean_models[1:]
        clean_key = api_key.strip() or None
        if clean_base is not None and not clean_base.startswith(("http://", "https://")):
            return render(
                request,
                "chat.html",
                {
                    "entry": chat_entry(request),
                    "domains": ("airline", "retail", "telecom", "mock"),
                    "error": "Base URL must start with http:// or https://.",
                    **provider_context(),
                },
                status_code=400,
            )
        updates: dict[str, str] = {
            "LLM_BASE_URL": clean_base or "",
            "LLM_MODEL": clean_model or "",
            "LLM_FALLBACK_MODELS": ",".join(clean_fallback),
        }
        if clean_key is not None:
            updates["LLM_API_KEY"] = clean_key
        env_path: Path = app.state.dotenv_path
        try:
            save_dotenv_values(env_path, updates)
        except OSError as exc:
            return render(
                request,
                "chat.html",
                {
                    "entry": chat_entry(request),
                    "domains": ("airline", "retail", "telecom", "mock"),
                    "error": f"Could not save {env_path}: {exc}",
                    **provider_context(),
                },
                status_code=400,
            )
        for name, value in updates.items():
            if value:
                os.environ[name] = value
            else:
                os.environ.pop(name, None)
        new_llm = cfg.llm.model_copy(
            update={
                "base_url": clean_base,
                "model": clean_model,
                "fallback_models": clean_fallback,
                "api_key": clean_key if clean_key is not None else cfg.llm.api_key,
            }
        )
        new_config = cfg.model_copy(update={"llm": new_llm})
        app.state.config = new_config
        if session_factory is None:
            app.state.session_factory = _default_session_factory(new_config)
        return RedirectResponse("/chat", status_code=303)

    # -- Approvals ----------------------------------------------------------

    def approval_items(include_all: bool) -> list[dict[str, Any]]:
        now = app.state.clock.now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        store_obj: ApprovalStore = app.state.store
        store_obj.expire_overdue(now)
        rows = store_obj.list_approvals(include_all=include_all)
        items: list[dict[str, Any]] = []
        for row in rows:
            expires = datetime.fromisoformat(row.expires_at)
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=UTC)
            seconds = max(0, int((expires - now).total_seconds()))
            items.append(
                {
                    "row": row,
                    "request": row.request_for_review(),
                    "seconds_left": seconds,
                    "expires_at": expires.isoformat(),
                }
            )
        return items

    def approvals_response(
        request: Request,
        *,
        include_all: bool,
        error: str | None = None,
        status_code: int = 200,
    ) -> Response:
        return render(
            request,
            "approvals.html",
            {
                "items": approval_items(include_all),
                "include_all": include_all,
                "error": error,
            },
            status_code=status_code,
        )

    @app.get("/approvals")
    def approvals_page(request: Request, all: bool = False) -> Response:
        return approvals_response(request, include_all=all)

    @app.post("/approvals/{approval_id}/decide", dependencies=[Depends(require_csrf)])
    def approvals_decide(
        request: Request,
        approval_id: str,
        decision: str = Form(...),
        reason: str = Form(""),
        arguments: str = Form(""),
    ) -> Response:
        store_obj: ApprovalStore = app.state.store
        try:
            row = store_obj.get(approval_id)
        except ApprovalStateError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        parsed_args: dict[str, Any] | None = None
        if decision == "edit":
            try:
                loaded = json.loads(arguments)
            except json.JSONDecodeError as exc:
                return approvals_response(
                    request,
                    include_all=True,
                    error=f"invalid JSON arguments: {exc.msg}",
                    status_code=400,
                )
            if not isinstance(loaded, dict):
                return approvals_response(
                    request,
                    include_all=True,
                    error="arguments must be a JSON object",
                    status_code=400,
                )
            parsed_args = dict(loaded)
        if decision not in ("approve", "reject", "edit"):
            raise HTTPException(status_code=400, detail="unknown decision")
        state = store_obj.load_state(row.session_id)
        guard: Any = None
        try:
            domain = state.domain if state is not None else "mock"
            from careagent.guard.engine import GuardEngine

            guard = GuardEngine(domain=domain, domain_config=load_domain_config(domain))
        except ConfigError:
            guard = None
        gateway = ApprovalGateway(store=store_obj, mode="queue", clock=app.state.clock, guard=guard)
        cleaned_reason = reason.strip() or None
        if decision == "approve":
            reviewer = ApprovalDecision(
                type="approved", approval_id=approval_id, reason=cleaned_reason
            )
        elif decision == "reject":
            reviewer = ApprovalDecision(
                type="rejected", approval_id=approval_id, reason=cleaned_reason
            )
        else:
            reviewer = ApprovalDecision(
                type="edited",
                approval_id=approval_id,
                arguments=parsed_args,
                reason=cleaned_reason,
            )
        try:
            gateway.decide(approval_id, reviewer, actor="console")
        except EditRefused as exc:
            return approvals_response(
                request,
                include_all=True,
                error=f"Edit refused by rule {exc.rule_id}: {exc.reason}. Next: {exc.next}",
                status_code=400,
            )
        except ApprovalStateError as exc:
            return approvals_response(request, include_all=True, error=str(exc), status_code=400)
        return RedirectResponse("/approvals", status_code=303)

    # -- Traces -------------------------------------------------------------

    @app.get("/traces")
    def traces_page(
        request: Request,
        run: str = "",
        q: str = "",
        type: str = "",
    ) -> Response:
        root_dir: Path = app.state.runs_dir
        try:
            sessions = list_sessions(root_dir, run=run.strip() or None)
        except (FileNotFoundError, ValueError):
            sessions = []
        if q.strip():
            needle = q.strip().lower()
            sessions = [item for item in sessions if needle in item.session_id.lower()]
        if type.strip():
            wanted = type.strip()
            filtered = []
            for item in sessions:
                try:
                    records = read_records(item.path)
                except (OSError, ValueError):
                    continue
                if any(record.type == wanted for record in records):
                    filtered.append(item)
            sessions = filtered
        runs: list[str] = []
        try:
            runs = sorted({item.run_id for item in list_sessions(root_dir)})
        except (FileNotFoundError, ValueError):
            runs = []
        return render(
            request,
            "traces.html",
            {
                "sessions": sessions,
                "runs": runs,
                "filters": {"run": run, "q": q, "type": type},
            },
        )

    @app.get("/traces/{session_id}")
    def trace_detail(request: Request, session_id: str, type: str = "") -> Response:
        root_dir: Path = app.state.runs_dir
        try:
            path = find_session_file(session_id, root_dir)
            summary = summarize_session(path)
            records = read_records(path)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        wanted = type.strip()
        shown = [r for r in records if not wanted or r.type == wanted]
        timeline = [
            {
                "seq": record.seq,
                "ts": record.ts,
                "step": record.step,
                "type": record.type,
                "payload": json.dumps(record.payload, indent=2, ensure_ascii=False, sort_keys=True),
            }
            for record in shown
        ]
        event_types = sorted({record.type for record in records})
        return render(
            request,
            "trace_detail.html",
            {
                "summary": summary,
                "timeline": timeline,
                "event_types": event_types,
                "filter_type": wanted,
                "total_events": len(records),
            },
        )

    # -- Reports ------------------------------------------------------------

    @app.get("/reports")
    def reports_page(request: Request) -> Response:
        root_dir: Path = app.state.runs_dir
        runs = _report_runs(root_dir)
        return render(request, "reports.html", {"runs": runs})

    @app.get("/reports/{run_id}")
    def report_detail(request: Request, run_id: str) -> Response:
        root_dir: Path = app.state.runs_dir
        run_dir = _find_run_dir(root_dir, run_id)
        report = _report_for(run_dir)
        if report is None:
            raise HTTPException(status_code=404, detail="report not found")
        return render(request, "report_detail.html", {"run_id": run_id, "report": report})

    @app.get("/reports/{run_id}/html")
    def report_html(run_id: str) -> Response:
        root_dir: Path = app.state.runs_dir
        run_dir = _find_run_dir(root_dir, run_id)
        report = _report_for(run_dir)
        if report is None:
            raise HTTPException(status_code=404, detail="report not found")
        return HTMLResponse(render_html(report))

    return app


def run_console(
    *,
    host: str,
    port: int,
    allow_remote: bool,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Validate bind security, build the app and serve it with uvicorn."""
    token = resolve_bind(
        host, allow_remote=allow_remote, environ=environ if environ is not None else os.environ
    )
    try:
        config = load_config()
    except ConfigError as exc:
        raise ConsoleConfigError(str(exc)) from exc
    app = create_app(config=config, token=token)
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")


__all__ = [
    "CHAT_COOKIE",
    "CONSOLE_HOST",
    "CSRF_COOKIE",
    "FAKE_MODEL",
    "STATIC_DIR",
    "TEMPLATES_DIR",
    "ConsoleConfigError",
    "create_app",
    "is_loopback",
    "resolve_bind",
    "run_console",
]
