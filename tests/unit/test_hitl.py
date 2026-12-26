"""Human-in-the-loop approvals: impact, risk, store, gateway, handoff, views.

Covers FR-H1..FR-H12.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from typer.testing import CliRunner

from careagent import cli
from careagent.adapters.llm_fake import FakeLLM, call, say
from careagent.config import AppConfig, DomainConfig, ToolConfig, TraceConfig
from careagent.core.history import assistant_tool_item
from careagent.core.machine import ReActMachine, action_hash
from careagent.core.models import (
    AgentState,
    Allow,
    ApprovalDecided,
    ApprovalDecision,
    ApprovalPending,
    ApprovalRequest,
    ApprovalShadowed,
    AssistantMessageItem,
    AwaitApproval,
    Block,
    CallTool,
    ConfirmationState,
    Counters,
    CustomerSaid,
    FactStoreData,
    FeedbackItem,
    NeedEvidence,
    Phase,
    Respond,
    ToolCallProposal,
    ToolKind,
    ToolResultItem,
    ToolReturned,
    ToolSpec,
    Usage,
    UserMessageItem,
)
from careagent.core.ports import (
    AllowAllGuard,
    AllowAllOutputGuard,
    NoApprovalPolicy,
    NullTrace,
)
from careagent.core.prompts import TRANSFER_MESSAGE, PromptSet
from careagent.guard.confirmation import ConfirmationVerdict
from careagent.guard.engine import GuardEngine
from careagent.guard.facts import FactStore
from careagent.hitl.gateway import ApprovalGateway, EditRefused
from careagent.hitl.handoff import FileHandoffStore, build_handoff
from careagent.hitl.impact import ImpactEstimator
from careagent.hitl.risk import RiskPolicy
from careagent.hitl.store import (
    AlreadyDecided,
    ApprovalNotFound,
    ApprovalStore,
    IllegalTransition,
)
from careagent.hitl.view import render_approval_request, render_stored_approval

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
POLICY = "POLICY: ask before changes."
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
READ_SPEC = ToolSpec(
    name="get_user",
    description="Read a user profile.",
    parameters={
        "type": "object",
        "properties": {"user_id": {"type": "string"}},
        "required": ["user_id"],
        "additionalProperties": False,
    },
    kind=ToolKind.READ,
)
TRANSFER_SPEC = ToolSpec(
    name="transfer_to_human_agents",
    description="Transfer the customer to a human agent.",
    parameters={
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": False,
    },
    kind=ToolKind.TRANSFER,
)


class FakeClock:
    """A mutable clock for expiry tests."""

    def __init__(self, now: datetime = NOW) -> None:
        self._now = now

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: int) -> None:
        self._now = self._now + timedelta(seconds=seconds)


class AlwaysPolicy:
    """Approval policy that always requires approval and describes the risk."""

    def required(self, proposal: ToolCallProposal, state: AgentState) -> bool:
        del proposal, state
        return True

    def describe(self, proposal: ToolCallProposal, state: AgentState) -> dict[str, Any]:
        del state
        return {
            "amount_usd": 900.0,
            "risk_reason": f"{proposal.tool} always requires approval",
            "facts_used": {"users.u1": {"user_id": "u1"}},
        }


class ScriptedGuard:
    """Plays a fixed list of guard verdicts."""

    def __init__(self, *verdicts: Any) -> None:
        self.verdicts = list(verdicts)
        self.proposals: list[ToolCallProposal] = []

    def evaluate(self, proposal: ToolCallProposal, state: AgentState) -> Any:
        del state
        self.proposals.append(proposal)
        return self.verdicts[len(self.proposals) - 1]


class RecordingHandoff:
    """Captures handoff creation calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[AgentState, str]] = []

    def create(self, state: AgentState, *, reason: str) -> str:
        self.calls.append((state, reason))
        return f"ho_{len(self.calls)}"


class ConfirmedJudge:
    """Confirmation judge that always says confirmed."""

    def judge(self, message: str, agent_message: str | None) -> ConfirmationVerdict:
        del agent_message
        return ConfirmationVerdict(status="confirmed", message=message, source="pattern")


def _state(
    *,
    session_id: str = "s1",
    domain: str = "mock",
    history: list[Any] | None = None,
    phase: Phase = Phase.RUNNING,
    pending: ToolCallProposal | None = None,
    pending_approval_id: str | None = None,
) -> AgentState:
    return AgentState(
        session_id=session_id,
        domain=domain,
        phase=phase,
        step=1,
        history=list(history or []),
        facts=FactStoreData(),
        pending=pending,
        pending_approval_id=pending_approval_id,
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )


def _machine(
    replies: Iterable[Any] = (),
    *,
    guard: Any = None,
    output_guard: Any = None,
    approval_policy: Any = None,
    approvals: Any = None,
    clock: FakeClock | None = None,
    handoff: Any = None,
    state_store: Any = None,
    trace: NullTrace | None = None,
) -> tuple[ReActMachine, FakeLLM, NullTrace]:
    prompts = PromptSet(policy=POLICY, tools=[READ_SPEC, UPDATE_SPEC, TRANSFER_SPEC])
    llm = FakeLLM(list(replies))
    sink = trace if trace is not None else NullTrace()
    machine = ReActMachine(
        prompts=prompts,
        llm=llm,
        guard=guard if guard is not None else AllowAllGuard(),
        output_guard=output_guard if output_guard is not None else AllowAllOutputGuard(),
        approvals=approvals if approvals is not None else _NullApprovals(),
        approval_policy=approval_policy if approval_policy is not None else NoApprovalPolicy(),
        trace=sink,
        clock=clock if clock is not None else FakeClock(),
        model="test-model",
        handoff=handoff,
        state_store=state_store,
    )
    return machine, llm, sink


class _NullApprovals:
    def request(self, req: ApprovalRequest) -> Any:
        raise RuntimeError(f"unexpected approval request {req.approval_id}")

    def consume(self, approval_id: str, action_hash_value: str) -> None:
        del approval_id, action_hash_value


def _request(
    *,
    approval_id: str = "apr_1",
    session_id: str = "s1",
    tool: str = "update_user",
    arguments: dict[str, Any] | None = None,
    created_at: datetime = NOW,
    expires_at: datetime | None = None,
) -> ApprovalRequest:
    args = arguments if arguments is not None else {"user_id": "u1", "name": "Ada"}
    return ApprovalRequest(
        approval_id=approval_id,
        session_id=session_id,
        step=1,
        tool=tool,
        arguments=args,
        action_hash=action_hash(session_id, tool, args),
        amount_usd=120.0,
        risk_reason="update_user always requires supervisor approval",
        guard_results=[Allow()],
        facts_used={"users.u1": {"user_id": "u1"}},
        thought="Update the name.",
        last_customer_message="Rename me to Ada",
        created_at=created_at,
        expires_at=expires_at if expires_at is not None else created_at + timedelta(seconds=900),
    )


def _tool_pair(
    call_id: str,
    tool: str,
    arguments: dict[str, Any],
    content: str,
    *,
    is_error: bool = False,
) -> list[Any]:
    return [
        assistant_tool_item(call_id=call_id, tool=tool, arguments=arguments, thought=None),
        ToolResultItem(call_id=call_id, tool=tool, content=content, is_error=is_error),
    ]


# ---------------------------------------------------------------------------
# FR-H1 impact and risk
# ---------------------------------------------------------------------------


def test_impact_estimator_amounts_per_write_tool() -> None:
    """FR-H1: amount per write tool comes from facts and tool arguments."""
    estimator = ImpactEstimator()
    airline = FactStore(
        domain="airline",
        facts={
            "reservations": {
                "R1": {
                    "reservation_id": "R1",
                    "cabin": "economy",
                    "passengers": [{"first_name": "A"}, {"first_name": "B"}],
                    "flights": [
                        {"flight_number": "F1", "date": "2024-06-01", "price": 100},
                    ],
                    "payment_history": [{"payment_id": "p1", "amount": 120}],
                }
            },
            "flights": {
                "F2": {
                    "origin": "SFO",
                    "destination": "JFK",
                    "prices": {"economy": 80, "business": 300},
                    "date": "2024-06-02",
                }
            },
        },
    )
    assert (
        estimator.estimate(
            "book_reservation",
            {"payment_methods": [{"payment_id": "c1", "amount": 300}, {"amount": "150.5"}]},
            airline,
        )
        == 450.5
    )
    assert estimator.estimate("book_reservation", {"payment_methods": "nope"}, airline) is None
    assert estimator.estimate("cancel_reservation", {"reservation_id": "R1"}, airline) == 120.0
    assert estimator.estimate("send_certificate", {"amount": 50}, airline) == 50.0
    assert (
        estimator.estimate(
            "update_reservation_flights",
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F2", "date": "2024-06-02"}],
            },
            airline,
        )
        == 40.0
    )  # old 100*2 vs new 80*2 -> difference 40
    assert (
        estimator.estimate(
            "update_reservation_flights",
            {"reservation_id": "R1", "cabin": "economy", "flights": []},
            airline,
        )
        == 200.0
    )
    assert (
        estimator.estimate(
            "update_reservation_flights",
            {"reservation_id": "R1", "cabin": "business", "flights": [{"flight_number": "X"}]},
            airline,
        )
        is None
    )
    retail = FactStore(
        domain="retail",
        facts={
            "orders": {
                "#W1": {
                    "order_id": "#W1",
                    "items": [
                        {"item_id": "i1", "price": 10.0},
                        {"item_id": "i2", "price": 25.0},
                    ],
                    "payment_history": [{"amount": 35.0}],
                }
            },
            "items": {"i3": {"item_id": "i3", "price": 30.0}},
        },
    )
    assert estimator.estimate("cancel_pending_order", {"order_id": "#W1"}, retail) == 35.0
    assert (
        estimator.estimate(
            "return_delivered_order_items",
            {"order_id": "#W1", "item_ids": ["i1", "i1", "i2"]},
            retail,
        )
        == 45.0
    )
    assert (
        estimator.estimate(
            "exchange_delivered_order_items",
            {"order_id": "#W1", "item_ids": ["i1", "i2"], "new_item_ids": ["i3", "i3"]},
            retail,
        )
        == 25.0
    )
    assert (
        estimator.estimate(
            "modify_pending_order_items",
            {"order_id": "#W1", "item_ids": ["i1"], "new_item_ids": ["missing"]},
            retail,
        )
        is None
    )
    telecom = FactStore(
        domain="telecom",
        facts={
            "lines": {"L1": {"line_id": "L1", "plan_id": "P1"}},
            "plans": {"P1": {"plan_id": "P1", "data_refueling_price_per_gb": 2.5}},
            "bills": {"B1": {"bill_id": "B1", "total_due": 75.0}},
        },
    )
    assert estimator.estimate("refuel_data", {"line_id": "L1", "gb_amount": "2"}, telecom) == 5.0
    assert estimator.estimate("send_payment_request", {"bill_id": "B1"}, telecom) == 75.0
    assert estimator.estimate("send_payment_request", {"bill_id": "B9"}, telecom) is None
    assert estimator.estimate("unknown_tool", {}, telecom) is None


def test_risk_policy_uses_yaml_mode_and_unknown_amount_is_over_threshold() -> None:
    """FR-H1: never/always/over_threshold, unknown amounts, missing tool means always."""
    config = DomainConfig(
        domain="airline",
        tools={
            "cancel_reservation": ToolConfig(kind=ToolKind.WRITE, approval="always"),
            "update_reservation_baggages": ToolConfig(kind=ToolKind.WRITE, approval="never"),
            "book_reservation": ToolConfig(kind=ToolKind.WRITE, approval="over_threshold"),
            "get_user_details": ToolConfig(kind=ToolKind.READ),
        },
    )
    history = [
        UserMessageItem(text="Booking payment 600 and reservation R1"),
        *_tool_pair(
            "c1",
            "get_reservation_details",
            {"reservation_id": "R1"},
            json.dumps({"reservation_id": "R1", "payment_history": [{"amount": 600}]}),
        ),
    ]
    state = _state(history=history)
    policy = RiskPolicy(domain_config=config, threshold_usd=500.0)
    assert (
        policy.required(ToolCallProposal(call_id="a", tool="get_user_details", arguments={}), state)
        is False
    )
    assert (
        policy.required(
            ToolCallProposal(
                call_id="a", tool="cancel_reservation", arguments={"reservation_id": "R1"}
            ),
            state,
        )
        is True
    )
    assert (
        policy.required(
            ToolCallProposal(call_id="a", tool="update_reservation_baggages", arguments={}), state
        )
        is False
    )
    assert (
        policy.required(
            ToolCallProposal(
                call_id="a",
                tool="book_reservation",
                arguments={"payment_methods": [{"payment_id": "p", "amount": 501}]},
            ),
            state,
        )
        is True
    )
    assert (
        policy.required(
            ToolCallProposal(
                call_id="a",
                tool="book_reservation",
                arguments={"payment_methods": [{"payment_id": "p", "amount": 500}]},
            ),
            state,
        )
        is False
    )
    assert (
        policy.required(ToolCallProposal(call_id="a", tool="book_reservation", arguments={}), state)
        is True
    )
    # Missing from the YAML counts as always.
    assert (
        policy.required(ToolCallProposal(call_id="a", tool="mystery_write", arguments={}), state)
        is True
    )
    description = policy.describe(
        ToolCallProposal(
            call_id="a", tool="cancel_reservation", arguments={"reservation_id": "R1"}
        ),
        state,
    )
    assert description["amount_usd"] == 600.0
    assert "always requires supervisor approval" in description["risk_reason"]
    assert "reservations.R1" in description["facts_used"]
    unknown = policy.describe(
        ToolCallProposal(call_id="a", tool="book_reservation", arguments={}), state
    )
    assert unknown["amount_usd"] is None
    assert "unknown" in unknown["risk_reason"]


# ---------------------------------------------------------------------------
# FR-H2 gateway modes
# ---------------------------------------------------------------------------


def test_gateway_modes_shadow_queue_deny_prompt(tmp_path: Path) -> None:
    """FR-H2: prompt, queue, shadow and deny modes behave as specified."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    clock = FakeClock()
    shadow = ApprovalGateway(store=store, mode="shadow", clock=clock)
    shadow_outcome = shadow.request(_request(approval_id="apr_shadow"))
    assert shadow_outcome == ApprovalShadowed(approval_id="apr_shadow", would_require=True)
    with pytest.raises(ApprovalNotFound):
        store.get("apr_shadow")

    queue = ApprovalGateway(store=store, mode="queue", clock=clock)
    queued = queue.request(_request(approval_id="apr_queue"))
    assert queued == ApprovalPending(approval_id="apr_queue")
    assert store.get("apr_queue").status == "pending"

    deny = ApprovalGateway(store=store, mode="deny", clock=clock)
    denied = deny.request(_request(approval_id="apr_deny"))
    assert isinstance(denied, ApprovalDecided)
    assert denied.status == "rejected"
    assert denied.reason == "hitl.mode=deny rejects automatically"
    assert store.get("apr_deny").status == "rejected"
    audit = store.list_audit()
    assert audit[-1]["decision"] == "rejected"
    assert audit[-1]["actor"] == "policy"

    prompted: list[ApprovalRequest] = []

    def approve_prompt(req: ApprovalRequest) -> ApprovalDecision:
        prompted.append(req)
        return ApprovalDecision(type="approved", approval_id=req.approval_id)

    prompt = ApprovalGateway(store=store, mode="prompt", clock=clock, prompter=approve_prompt)
    approved = prompt.request(_request(approval_id="apr_prompt"))
    assert isinstance(approved, ApprovalDecided)
    assert approved.status == "approved"
    assert len(prompted) == 1
    assert store.get("apr_prompt").status == "approved"

    pending_prompt = ApprovalGateway(
        store=store, mode="prompt", clock=clock, prompter=lambda req: None
    )
    assert pending_prompt.request(_request(approval_id="apr_wait")) == ApprovalPending(
        approval_id="apr_wait"
    )


# ---------------------------------------------------------------------------
# FR-H3 view model and CLI
# ---------------------------------------------------------------------------


def test_approval_view_shows_every_required_field() -> None:
    """FR-H3: a request view shows action, arguments, amount, risk, guards, thought and timeout."""
    request = _request(expires_at=NOW + timedelta(seconds=90))
    text = render_approval_request(request, now=NOW)
    assert text == (
        "Approval: apr_1\n"
        "Session: s1  Step: 1  Status: pending\n"
        "Tool: update_user\n"
        'Arguments: {"user_id":"u1","name":"Ada"}\n'
        "Amount: $120.00\n"
        "Risk: update_user always requires supervisor approval\n"
        "Guard results: allow\n"
        'Facts used: {"users.u1":{"user_id":"u1"}}\n'
        "Thought: Update the name.\n"
        "Last customer message: Rename me to Ada\n"
        f"Created: {request.created_at.isoformat()}  "
        f"Expires: {request.expires_at.isoformat()}  Time left: 1m 30s"
    )
    assert "unknown" in render_approval_request(
        _request(arguments={"user_id": "u1", "name": "Ada"}).model_copy(
            update={"amount_usd": None}
        ),
        now=NOW,
    )


def test_cli_approvals_list_show_and_decide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    """FR-H3, FR-H4, FR-H6: approvals list/show/decide work against the SQLite store."""
    monkeypatch.chdir(repo_root)
    config = AppConfig(trace=TraceConfig(dir=str(tmp_path / "runs")))
    monkeypatch.setattr(cli, "load_config", lambda *args, **kwargs: config)
    store = ApprovalStore(tmp_path / "runs" / "approvals.sqlite3")
    live = datetime.now(UTC)
    store.request(
        _request(
            approval_id="apr_cli",
            created_at=live,
            expires_at=live + timedelta(seconds=900),
        )
    )
    store.request(
        _request(
            approval_id="apr_cli2",
            created_at=live,
            expires_at=live + timedelta(seconds=900),
        )
    )

    listed = runner.invoke(cli.app, ["approvals", "list"], prog_name="careagent")
    assert listed.exit_code == 0
    assert "apr_cli" in listed.stdout
    assert "pending" in listed.stdout
    assert "$120.00" in listed.stdout

    shown = runner.invoke(cli.app, ["approvals", "show", "apr_cli"], prog_name="careagent")
    assert shown.exit_code == 0
    assert "Tool: update_user" in shown.stdout
    assert "Time left:" in shown.stdout

    decided = runner.invoke(
        cli.app,
        ["approvals", "decide", "apr_cli", "--decision", "approve"],
        prog_name="careagent",
    )
    assert decided.exit_code == 0
    assert "Approval apr_cli: approved" in decided.stdout
    assert store.get("apr_cli").status == "approved"

    again = runner.invoke(
        cli.app,
        ["approvals", "decide", "apr_cli", "--decision", "reject", "--reason", "late"],
        prog_name="careagent",
    )
    assert again.exit_code == 1
    assert "already approved" in again.stderr

    missing = runner.invoke(cli.app, ["approvals", "show", "nope"], prog_name="careagent")
    assert missing.exit_code == 1
    assert "was not found" in missing.stderr

    bad_edit = runner.invoke(
        cli.app,
        ["approvals", "decide", "apr_cli2", "--decision", "edit", "--arguments", "not json"],
        prog_name="careagent",
    )
    assert bad_edit.exit_code == 1
    assert "invalid JSON" in bad_edit.stderr


def test_inline_prompt_approve_reject_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-H2, FR-H3: the inline CLI prompter returns approve, reject and edit decisions."""
    request = _request(approval_id="apr_prompt")
    lines = iter(["approve"])
    monkeypatch.setattr(cli, "_read_line", lambda prompt: next(lines, None))
    decision = cli._prompt_approval(request)
    assert decision.type == "approved"
    assert decision.approval_id == "apr_prompt"

    lines = iter(["reject", "too risky"])
    monkeypatch.setattr(cli, "_read_line", lambda prompt: next(lines, None))
    rejected = cli._prompt_approval(request)
    assert rejected.type == "rejected"
    assert rejected.reason == "too risky"

    lines = iter(["nonsense", "edit", '{"user_id": "u1", "name": "Grace"}', "legal name"])
    monkeypatch.setattr(cli, "_read_line", lambda prompt: next(lines, None))
    edited = cli._prompt_approval(request)
    assert edited.type == "edited"
    assert edited.arguments == {"user_id": "u1", "name": "Grace"}
    assert edited.reason == "legal name"


# ---------------------------------------------------------------------------
# FR-H4 decisions and edits
# ---------------------------------------------------------------------------


def test_gateway_edit_refused_stays_pending_and_valid_edit_is_bound(
    tmp_path: Path,
) -> None:
    """FR-H4, FR-H5: a refused edit leaves the request pending; a valid edit binds new args."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    clock = FakeClock()
    request = _request(approval_id="apr_edit")
    store.request(request)
    state = _state(history=[UserMessageItem(text="Rename me to Grace u1")])
    store.save_state(state)
    guard = ScriptedGuard(
        Block(rule_id="RULE-X", reason="not allowed", next="ask the customer"),
        NeedEvidence(rule_id="RULE-E", calls=[]),
        Allow(),
    )
    gateway = ApprovalGateway(
        store=store, mode="queue", clock=clock, guard=guard, refusal_handler=None
    )
    with pytest.raises(EditRefused, match="RULE-X"):
        gateway.decide(
            "apr_edit",
            ApprovalDecision(
                type="edited", approval_id="apr_edit", arguments={"user_id": "u1", "name": "X"}
            ),
            actor="reviewer",
        )
    assert store.get("apr_edit").status == "pending"
    assert store.list_audit() == []

    with pytest.raises(EditRefused, match="RULE-E"):
        gateway.decide(
            "apr_edit",
            ApprovalDecision(
                type="edited", approval_id="apr_edit", arguments={"user_id": "u1", "name": "Y"}
            ),
            actor="reviewer",
        )
    assert store.get("apr_edit").status == "pending"

    with pytest.raises(EditRefused, match="must include replacement arguments"):
        gateway.decide(
            "apr_edit",
            ApprovalDecision(type="edited", approval_id="apr_edit"),
            actor="reviewer",
        )
    with pytest.raises(EditRefused, match="must not contain 'thought'"):
        gateway.decide(
            "apr_edit",
            ApprovalDecision(
                type="edited",
                approval_id="apr_edit",
                arguments={"thought": "sneaky", "user_id": "u1", "name": "Z"},
            ),
            actor="reviewer",
        )
    assert store.get("apr_edit").status == "pending"

    outcome = gateway.decide(
        "apr_edit",
        ApprovalDecision(
            type="edited",
            approval_id="apr_edit",
            arguments={"user_id": "u1", "name": "Grace"},
            reason="legal name",
        ),
        actor="reviewer",
    )
    assert outcome.status == "edited"
    assert outcome.arguments == {"user_id": "u1", "name": "Grace"}
    row = store.get("apr_edit")
    assert row.status == "edited"
    assert row.final_arguments == {"user_id": "u1", "name": "Grace"}
    assert row.action_hash == action_hash("s1", "update_user", {"user_id": "u1", "name": "Grace"})
    audit = store.list_audit()
    assert len(audit) == 1
    assert audit[0]["decision"] == "edited"
    assert audit[0]["actor"] == "reviewer"
    assert audit[0]["reason"] == "legal name"
    assert json.loads(audit[0]["original_arguments_json"]) == {"user_id": "u1", "name": "Ada"}
    assert json.loads(audit[0]["final_arguments_json"]) == {"user_id": "u1", "name": "Grace"}
    with pytest.raises(IllegalTransition, match="bound to different arguments"):
        store.consume("apr_edit", request.action_hash, now=NOW)
    store.consume("apr_edit", row.action_hash, now=NOW)
    assert store.get("apr_edit").status == "consumed"
    with pytest.raises(AlreadyDecided, match="already consumed"):
        store.consume("apr_edit", row.action_hash, now=NOW)

    # A refused edit surfaces to the inline reviewer through the refusal handler.
    store.request(_request(approval_id="apr_prompt"))
    refusals: list[EditRefused] = []
    answers = iter(
        [
            ApprovalDecision(
                type="edited", approval_id="apr_prompt", arguments={"user_id": "u1", "name": "No"}
            ),
            ApprovalDecision(type="approved", approval_id="apr_prompt"),
        ]
    )
    blocking = ScriptedGuard(Block(rule_id="RULE-X", reason="not allowed", next="fix it"), Allow())
    prompt_gateway = ApprovalGateway(
        store=store,
        mode="prompt",
        clock=clock,
        guard=blocking,
        prompter=lambda req: next(answers),
        refusal_handler=refusals.append,
    )
    final = prompt_gateway.request(_request(approval_id="apr_prompt"))
    assert isinstance(final, ApprovalDecided)
    assert final.status == "approved"
    assert len(refusals) == 1
    assert refusals[0].rule_id == "RULE-X"


# ---------------------------------------------------------------------------
# FR-H5, FR-H6, FR-H9 store state machine, races, expiry, audit
# ---------------------------------------------------------------------------


def test_store_state_machine_rejects_illegal_transitions(tmp_path: Path) -> None:
    """FR-H5: approvals are single use and only follow legal state transitions."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    request = _request(approval_id="apr_sm")
    assert store.request(request) == ApprovalPending(approval_id="apr_sm")
    with pytest.raises(IllegalTransition, match="illegal transition pending -> consumed"):
        store.consume("apr_sm", request.action_hash, now=NOW)
    decided = store.decide("apr_sm", status="approved", actor="rev", now=NOW, reason="ok")
    assert decided.status == "approved"
    with pytest.raises(AlreadyDecided, match="already approved"):
        store.decide("apr_sm", status="rejected", actor="rev2", now=NOW)
    with pytest.raises(IllegalTransition, match="bound to different arguments"):
        store.consume("apr_sm", action_hash("s1", "update_user", {"user_id": "other"}), now=NOW)
    store.consume("apr_sm", request.action_hash, now=NOW)
    with pytest.raises(AlreadyDecided, match="already consumed"):
        store.consume("apr_sm", request.action_hash, now=NOW)
    with pytest.raises(AlreadyDecided, match="already consumed"):
        store.request(request)

    rejected_req = _request(approval_id="apr_rej")
    store.request(rejected_req)
    store.decide("apr_rej", status="rejected", actor="rev", now=NOW, reason="no")
    with pytest.raises(IllegalTransition, match="illegal transition rejected -> consumed"):
        store.consume("apr_rej", rejected_req.action_hash, now=NOW)
    with pytest.raises(ApprovalNotFound):
        store.decide("missing", status="approved", actor="rev", now=NOW)


def test_two_racing_reviewers_exactly_one_wins(tmp_path: Path) -> None:
    """FR-H5: two reviewers racing on the same request produce exactly one decision."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    store.request(_request(approval_id="apr_race"))
    barrier = threading.Barrier(2)
    results: list[Any] = []
    errors: list[Exception] = []
    lock = threading.Lock()

    def review(status: Literal["approved", "rejected"], actor: str) -> None:
        gateway = ApprovalGateway(store=ApprovalStore(store.path), mode="queue", clock=FakeClock())
        barrier.wait()
        try:
            outcome = gateway.decide(
                "apr_race",
                ApprovalDecision(type=status, approval_id="apr_race"),
                actor=actor,
                now=NOW,
            )
            with lock:
                results.append(outcome)
        except Exception as exc:
            with lock:
                errors.append(exc)

    threads = [
        threading.Thread(target=review, args=("approved", "alice")),
        threading.Thread(target=review, args=("rejected", "bob")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], AlreadyDecided)
    audit = store.list_audit()
    assert len(audit) == 1
    assert audit[0]["actor"] in ("alice", "bob")


def test_expiry_with_fake_clock_means_rejected(tmp_path: Path) -> None:
    """FR-H6: past the deadline a request expires, is rejected, and can never execute."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    clock = FakeClock()
    gateway = ApprovalGateway(store=store, mode="queue", clock=clock, timeout_seconds=900)
    request = _request(approval_id="apr_exp", expires_at=NOW + timedelta(seconds=900))
    assert gateway.request(request) == ApprovalPending(approval_id="apr_exp")
    clock.advance(901)
    outcome = gateway.decide(
        "apr_exp",
        ApprovalDecision(type="approved", approval_id="apr_exp"),
        actor="late",
    )
    assert outcome.status == "expired"
    assert outcome.reason == "approval request expired"
    row = store.get("apr_exp")
    assert row.status == "expired"
    with pytest.raises(IllegalTransition, match="illegal transition expired -> consumed"):
        store.consume("apr_exp", request.action_hash, now=clock.now())
    audit = store.list_audit()
    assert audit[-1]["decision"] == "expired"
    assert audit[-1]["actor"] == "system"

    # Bulk expiry marks overdue requests once and keeps a single audit row each time.
    store.request(_request(approval_id="apr_exp2", expires_at=NOW + timedelta(seconds=10)))
    expired = store.expire_overdue(clock.now())
    assert [item.approval_id for item in expired] == ["apr_exp2"]
    assert store.expire_overdue(clock.now()) == []
    assert len(store.list_audit()) == 2


def test_audit_is_append_only_and_failed_audit_rolls_back_decision(
    tmp_path: Path,
) -> None:
    """FR-H9: audit rejects UPDATE/DELETE; a failed audit write leaves the request pending."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    store.request(_request(approval_id="apr_audit"))
    store.decide("apr_audit", status="approved", actor="rev", now=NOW, reason="ok")
    conn = sqlite3.connect(store.path)
    try:
        with pytest.raises(Exception, match="append-only"):
            conn.execute("UPDATE audit SET reason = 'changed'")
        with pytest.raises(Exception, match="append-only"):
            conn.execute("DELETE FROM audit")
    finally:
        conn.close()
    assert len(store.list_audit()) == 1

    broken = ApprovalStore(tmp_path / "broken.sqlite3")
    broken.request(_request(approval_id="apr_broken"))
    raw = sqlite3.connect(broken.path)
    try:
        raw.execute("DROP TRIGGER audit_no_update")
        raw.execute("DROP TRIGGER audit_no_delete")
        raw.execute("DROP TABLE audit")
        raw.commit()
    finally:
        raw.close()
    with pytest.raises(Exception, match="no such table: audit"):
        broken.decide("apr_broken", status="approved", actor="rev", now=NOW)
    assert broken.get("apr_broken").status == "pending"


# ---------------------------------------------------------------------------
# FR-H7, FR-H8, FR-H10 machine integration
# ---------------------------------------------------------------------------


def test_machine_resume_reruns_guard_after_wait(tmp_path: Path) -> None:
    """FR-H7: resume re-runs the guard because facts may have changed while waiting."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    clock = FakeClock()
    gateway = ApprovalGateway(store=store, mode="queue", clock=clock)
    guard = ScriptedGuard(
        Allow(), Block(rule_id="RULE-CHANGED", reason="facts changed", next="explain")
    )
    machine, llm, _ = _machine(
        [
            call(
                "update_user",
                {"thought": "Rename.", "user_id": "u1", "name": "Ada"},
                call_id="upd",
            ),
            say("The facts changed, so I cannot do that."),
        ],
        guard=guard,
        approval_policy=AlwaysPolicy(),
        approvals=gateway,
        state_store=store,
    )
    state = _state()
    paused = machine.step(state, CustomerSaid(text="Rename me to Ada"))
    assert isinstance(paused, AwaitApproval)
    assert store.load_state("s1") is not None
    assert store.load_state("s1").phase == Phase.AWAITING_APPROVAL  # type: ignore[union-attr]
    clock.advance(30)
    outcome = gateway.decide(
        paused.approval_id,
        ApprovalDecision(type="approved", approval_id=paused.approval_id),
        actor="rev",
    )
    assert isinstance(outcome, ApprovalDecided)
    resumed = machine.resume(state, ApprovalDecision.from_outcome(outcome))
    assert isinstance(resumed, Respond)
    assert resumed.message == "The facts changed, so I cannot do that."
    assert len(guard.proposals) == 2
    feedback = [item for item in state.history if isinstance(item, FeedbackItem)]
    assert "RULE-CHANGED" in feedback[-1].text
    assert len(llm.requests) == 2
    assert store.get(paused.approval_id).status == "approved"
    # The blocked action was never emitted and the approval was never consumed.
    assert [item for item in state.history if isinstance(item, ToolResultItem)][
        -1
    ].is_error is False


def test_machine_approval_request_is_enriched_and_consumed_once(tmp_path: Path) -> None:
    """FR-H3, FR-H5: approval requests carry amount/risk/facts; consume happens at emission."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    gateway = ApprovalGateway(store=store, mode="queue", clock=FakeClock())
    machine, _, trace = _machine(
        [call("update_user", {"thought": "Rename.", "user_id": "u1", "name": "Ada"})],
        approval_policy=AlwaysPolicy(),
        approvals=gateway,
        state_store=store,
    )
    state = _state()
    paused = machine.step(state, CustomerSaid(text="Rename me to Ada"))
    assert isinstance(paused, AwaitApproval)
    row = store.get(paused.approval_id)
    assert row.request.amount_usd == 900.0
    assert "always requires approval" in row.request.risk_reason
    assert row.request.facts_used == {"users.u1": {"user_id": "u1"}}
    requested = [event for event in trace.events if event.type == "approval.requested"]
    assert requested[-1].payload["amount_usd"] == 900.0
    assert row.status == "pending"

    outcome = gateway.decide(
        paused.approval_id,
        ApprovalDecision(type="approved", approval_id=paused.approval_id),
        actor="rev",
    )
    assert store.get(paused.approval_id).status == "approved"
    resumed = machine.resume(state, ApprovalDecision.from_outcome(outcome))
    assert isinstance(resumed, CallTool)
    assert store.get(paused.approval_id).status == "consumed"
    emitted = [event for event in trace.events if event.type == "action.emitted"]
    assert emitted[-1].payload["approval_id"] == paused.approval_id


def test_pending_approval_and_state_survive_process_restart(tmp_path: Path) -> None:
    """FR-H8: a pending request and paused state survive a restart and run exactly once."""
    db_path = tmp_path / "approvals.sqlite3"
    script = tmp_path / "pause_script.py"
    script.write_text(
        "\n".join(
            [
                "import sys",
                "from datetime import UTC, datetime",
                "from careagent.core.machine import ReActMachine",
                "from careagent.core.models import (",
                "    AgentState, ConfirmationState, Counters, CustomerSaid, FactStoreData,",
                "    ToolKind, ToolSpec, Usage,",
                ")",
                "from careagent.core.ports import AllowAllGuard, AllowAllOutputGuard, NullTrace",
                "from careagent.core.prompts import PromptSet",
                "from careagent.hitl.gateway import ApprovalGateway",
                "from careagent.hitl.store import ApprovalStore",
                "class Clock:",
                "    def now(self): return datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)",
                "class Policy:",
                "    def required(self, proposal, state): return True",
                "class LLM:",
                "    def complete(self, request):",
                "        from careagent.core.models import LLMReply, RawToolCall",
                "        return LLMReply(tool_calls=[RawToolCall(",
                "            call_id='upd', name='update_user',",
                '            arguments=\'{"thought": "rename", "user_id": "u1", '
                '"name": "Ada"}\')])',
                "work = ToolSpec(name='update_user', description='u', kind=ToolKind.WRITE,",
                "    parameters={'type': 'object', 'properties': {'user_id': {'type': 'string'},",
                "    'name': {'type': 'string'}}, 'required': ['user_id', 'name'],",
                "    'additionalProperties': False})",
                "store = ApprovalStore(sys.argv[1])",
                "gateway = ApprovalGateway(store=store, mode='queue', clock=Clock())",
                "machine = ReActMachine(prompts=PromptSet(policy='P', tools=[work]), llm=LLM(),",
                "    guard=AllowAllGuard(), output_guard=AllowAllOutputGuard(), approvals=gateway,",
                "    approval_policy=Policy(), trace=NullTrace(), clock=Clock(), model='m',",
                "    state_store=store)",
                "state = AgentState(session_id='s1', domain='mock', history=[],",
                "    facts=FactStoreData(), confirmation=ConfirmationState(), counters=Counters(),",
                "    usage=Usage())",
                "result = machine.step(state, CustomerSaid(text='Rename me to Ada'))",
                "print(result.approval_id)",
            ]
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, str(script), str(db_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    approval_id = completed.stdout.strip().splitlines()[-1]
    store = ApprovalStore(db_path)
    restarted = store.load_state("s1")
    assert restarted is not None
    assert restarted.phase == Phase.AWAITING_APPROVAL
    assert restarted.pending is not None
    assert restarted.pending_approval_id == approval_id
    assert store.get(approval_id).status == "pending"

    clock = FakeClock()
    gateway = ApprovalGateway(store=store, mode="queue", clock=clock)
    outcome = gateway.decide(
        approval_id, ApprovalDecision(type="approved", approval_id=approval_id), actor="rev"
    )
    machine, llm, _ = _machine([], approval_policy=AlwaysPolicy(), approvals=gateway)
    resumed = machine.resume(restarted, ApprovalDecision.from_outcome(outcome))
    assert isinstance(resumed, CallTool)
    assert resumed.tool == "update_user"
    assert resumed.call_id == "upd"
    assert len(llm.requests) == 0
    assert store.get(approval_id).status == "consumed"
    with pytest.raises(AlreadyDecided):
        store.consume(
            approval_id, action_hash("s1", "update_user", {"user_id": "u1", "name": "Ada"})
        )
    # A reloaded state cannot be resumed a second time: the action ran exactly once.
    second = machine.resume(restarted, ApprovalDecision.from_outcome(outcome))
    assert getattr(second, "error_type", None) == "invalid_phase"


def test_rejected_action_hash_cannot_be_requested_again(tmp_path: Path) -> None:
    """FR-H10: after a rejection the same action hash is blocked; new arguments may ask again."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    gateway = ApprovalGateway(store=store, mode="queue", clock=FakeClock())
    machine, _llm, trace = _machine(
        [
            call(
                "update_user",
                {"thought": "Rename.", "user_id": "u1", "name": "Ada"},
                call_id="upd1",
            ),
            say("Understood, I will not do that."),
            call(
                "update_user",
                {"thought": "Try again.", "user_id": "u1", "name": "Ada"},
                call_id="upd2",
            ),
            say("That action was rejected, so I cannot repeat it."),
        ],
        approval_policy=AlwaysPolicy(),
        approvals=gateway,
    )
    state = _state()
    paused = machine.step(state, CustomerSaid(text="Rename me to Ada"))
    assert isinstance(paused, AwaitApproval)
    rejected = gateway.decide(
        paused.approval_id,
        ApprovalDecision(type="rejected", approval_id=paused.approval_id, reason="wrong spelling"),
        actor="rev",
    )
    first = machine.resume(state, ApprovalDecision.from_outcome(rejected))
    assert isinstance(first, Respond)
    assert "wrong spelling" in next(
        item.text for item in state.history if isinstance(item, FeedbackItem)
    )

    second = machine.step(state, CustomerSaid(text="Please just do it."))
    assert isinstance(second, Respond)
    blocks = [
        event
        for event in trace.events
        if event.type == "guardrail.evaluated"
        and event.payload.get("rule_id") == "APPROVAL-REJECTED"
    ]
    assert len(blocks) == 1
    assert len(store.list_approvals(include_all=True)) == 1
    feedback = [item for item in state.history if isinstance(item, FeedbackItem)]
    assert "APPROVAL-REJECTED" in feedback[-1].text

    # A different action hash may still request approval.
    assert action_hash("s1", "update_user", {"user_id": "u1", "name": "Ada"}) != action_hash(
        "s1", "update_user", {"user_id": "u1", "name": "Grace"}
    )


# ---------------------------------------------------------------------------
# FR-H11 handoff packet
# ---------------------------------------------------------------------------


def test_handoff_packet_lists_identity_requests_writes_and_blocks(tmp_path: Path) -> None:
    """FR-H11: a transfer creates a packet with identity, requests, writes and blocked attempts."""
    history: list[Any] = [
        UserMessageItem(text="Cancel reservation R1"),
        *_tool_pair(
            "r0",
            "get_user_details",
            {"user_id": "u1"},
            json.dumps({"user_id": "u1", "name": {"first_name": "Ada", "last_name": "Lovelace"}}),
        ),
        AssistantMessageItem(content="Let me check that for you."),
        *_tool_pair(
            "b1",
            "cancel_reservation",
            {"reservation_id": "R1"},
            json.dumps(
                {
                    "status": "blocked",
                    "rule": "AIR-CANCEL-ELIGIBLE",
                    "reason": "not eligible",
                    "next": "explain",
                }
            ),
        ),
        *_tool_pair(
            "w1",
            "update_reservation_baggages",
            {"reservation_id": "R1", "total_baggages": 1},
            json.dumps({"reservation_id": "R1", "total_baggages": 1}),
        ),
        UserMessageItem(text="Please connect me to a person."),
    ]
    state = _state(
        domain="airline",
        history=history,
        phase=Phase.TRANSFERRING,
    )
    kinds = {
        "get_user_details": ToolKind.READ,
        "cancel_reservation": ToolKind.WRITE,
        "update_reservation_baggages": ToolKind.WRITE,
        "transfer_to_human_agents": ToolKind.TRANSFER,
    }
    packet = build_handoff(
        state,
        reason="customer asked for a human",
        trace_link="runs/r1/traces/s1.jsonl",
        tool_kinds=kinds,
        clock=FakeClock(),
    )
    assert packet.handoff_id.startswith("ho_")
    assert packet.customer_identity["users"] == [{"user_id": "u1", "name": "Ada Lovelace"}]
    assert packet.finished_requests == ["Cancel reservation R1"]
    assert packet.open_requests == ["Please connect me to a person."]
    assert packet.executed_writes == [
        {
            "tool": "update_reservation_baggages",
            "arguments": {"reservation_id": "R1", "total_baggages": 1},
        }
    ]
    assert packet.blocked_attempts == [
        {
            "tool": "cancel_reservation",
            "arguments": {"reservation_id": "R1"},
            "status": "blocked",
            "reason": "not eligible",
            "rule_id": "AIR-CANCEL-ELIGIBLE",
        }
    ]
    assert packet.trace_link == "runs/r1/traces/s1.jsonl"

    store = FileHandoffStore(tmp_path / "handoffs", tool_kinds=kinds, clock=FakeClock())
    handoff_id = store.create(state, reason="customer asked for a human")
    saved = json.loads((tmp_path / "handoffs" / f"{handoff_id}.json").read_text(encoding="utf-8"))
    assert saved["blocked_attempts"][0]["tool"] == "cancel_reservation"
    assert store.packets[-1].handoff_id == handoff_id


def test_machine_transfer_creates_handoff_and_traces_it() -> None:
    """FR-H11: a successful transfer creates a handoff packet and traces handoff.created."""
    port = RecordingHandoff()
    machine, _, trace = _machine(
        [
            call(
                "transfer_to_human_agents",
                {"thought": "Transfer.", "summary": "customer asked"},
                call_id="t1",
            )
        ],
        handoff=port,
    )
    state = _state()
    first = machine.step(state, CustomerSaid(text="I want a human."))
    assert isinstance(first, CallTool)
    assert first.tool == "transfer_to_human_agents"
    second = machine.step(state, ToolReturned(call_id="t1", content="{}"))
    assert isinstance(second, Respond)
    assert second.message == TRANSFER_MESSAGE
    assert port.calls[0][1] == "transfer_to_human_agents"
    assert port.calls[0][0] is state
    created = [event for event in trace.events if event.type == "handoff.created"]
    assert created[0].payload == {
        "handoff_id": "ho_1",
        "reason": "transfer_to_human_agents",
        "domain": "mock",
    }


# ---------------------------------------------------------------------------
# FR-H12 shadow mode
# ---------------------------------------------------------------------------


def test_shadow_mode_same_messages_as_hitl_off(tmp_path: Path) -> None:
    """FR-H12: shadow mode traces approval.shadowed and emits the same messages as HITL off."""
    script = [
        call(
            "update_user",
            {"thought": "Rename.", "user_id": "u1", "name": "Ada"},
            call_id="upd",
        ),
        say("All done."),
    ]
    plain, _, plain_trace = _machine(script)
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    shadow = ApprovalGateway(store=store, mode="shadow", clock=FakeClock())
    shadowed, _, shadow_trace = _machine(
        script,
        approvals=shadow,
        approval_policy=AlwaysPolicy(),
    )
    first_state, second_state = _state(), _state()
    first_actions: list[Any] = []
    second_actions: list[Any] = []
    for state, machine, actions in (
        (first_state, plain, first_actions),
        (second_state, shadowed, second_actions),
    ):
        result = machine.step(state, CustomerSaid(text="Rename me to Ada"))
        assert isinstance(result, CallTool)
        actions.append((result.call_id, result.tool, result.arguments))
        reply = machine.step(state, ToolReturned(call_id="upd", content='{"ok": true}'))
        assert isinstance(reply, Respond)
        actions.append(("message", reply.message, None))
    assert first_actions == second_actions
    assert [event.type for event in shadow_trace.events].count("approval.shadowed") == 1
    assert [event.type for event in plain_trace.events].count("approval.shadowed") == 0
    payload = next(
        event.payload for event in shadow_trace.events if event.type == "approval.shadowed"
    )
    assert payload["tool"] == "update_user"
    assert payload["would_require"] is True
    assert payload["action_hash"] == action_hash(
        "s1", "update_user", {"user_id": "u1", "name": "Ada"}
    )
    assert store.list_approvals(include_all=True) == []


# ---------------------------------------------------------------------------
# Real guard integration for edited arguments and decision views
# ---------------------------------------------------------------------------


def test_real_guard_rejects_ungrounded_edited_arguments(tmp_path: Path) -> None:
    """FR-H4: edited arguments pass the whole guard again; ungrounded ids are refused."""
    config = DomainConfig(
        domain="mock",
        tools={
            "update_user": ToolConfig(kind=ToolKind.WRITE, approval="always"),
            "get_user": ToolConfig(kind=ToolKind.READ),
        },
    )
    specs = [READ_SPEC, UPDATE_SPEC]
    guard = GuardEngine(
        domain="mock",
        domain_config=config,
        tool_specs=specs,
        confirmation_judge=ConfirmedJudge(),
    )
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    request = _request(approval_id="apr_ground")
    store.request(request)
    state = _state(history=[UserMessageItem(text="Rename u1 to Ada")])
    store.save_state(state)
    gateway = ApprovalGateway(store=store, mode="queue", clock=FakeClock(), guard=guard)
    with pytest.raises(EditRefused) as excinfo:
        gateway.decide(
            "apr_ground",
            ApprovalDecision(
                type="edited",
                approval_id="apr_ground",
                arguments={"user_id": "ghost_999", "name": "Ada"},
            ),
            actor="rev",
        )
    assert excinfo.value.rule_id == "GEN-GROUNDED"
    assert store.get("apr_ground").status == "pending"
    assert render_stored_approval(store.get("apr_ground")).startswith("Approval: apr_ground")
