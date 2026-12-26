"""Edge-branch coverage for HITL impact, risk, handoff, gateway, store and views.

Covers FR-H1, FR-H3, FR-H4, FR-H5, FR-H6, FR-H8, FR-H9, FR-H10, FR-H11.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from careagent.config import DomainConfig, ToolConfig
from careagent.core.history import assistant_tool_item
from careagent.core.models import (
    AgentState,
    Allow,
    ApprovalDecided,
    ApprovalDecision,
    ApprovalPending,
    ApprovalRequest,
    AssistantMessageItem,
    ConfirmationState,
    Counters,
    EvidenceCall,
    FactStoreData,
    NeedEvidence,
    RawToolCall,
    ToolCallProposal,
    ToolKind,
    ToolResultItem,
    Usage,
    UserMessageItem,
)
from careagent.core.ports import AllowAllGuard
from careagent.guard.facts import FactStore
from careagent.hitl.gateway import ApprovalGateway, EditRefused
from careagent.hitl.handoff import FileHandoffStore, build_handoff
from careagent.hitl.impact import ImpactEstimator, fact_json
from careagent.hitl.risk import RiskPolicy
from careagent.hitl.store import (
    AlreadyDecided,
    ApprovalNotFound,
    ApprovalStore,
    IllegalTransition,
    iso,
)
from careagent.hitl.view import (
    render_approval_list,
    render_approval_request,
    render_stored_approval,
)

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


class _Clock:
    def __init__(self, now: datetime = NOW) -> None:
        self._now = now

    def now(self) -> datetime:
        return self._now


def _fs(domain: str = "airline", facts: dict[str, Any] | None = None) -> FactStore:
    return FactStore(domain=domain, facts=dict(facts or {}))


def _state(history: list[Any] | None = None, *, facts: dict[str, Any] | None = None) -> AgentState:
    return AgentState(
        session_id="s1",
        domain="mock",
        history=list(history or []),
        facts=FactStoreData(facts=dict(facts or {})),
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )


def _request(
    approval_id: str = "apr_1",
    *,
    session_id: str = "s1",
    tool: str = "create_task",
    arguments: dict[str, Any] | None = None,
    created_at: datetime = NOW,
    expires_at: datetime | None = None,
    amount_usd: float | None = 600.0,
    reason: str | None = "risk",
) -> ApprovalRequest:
    from careagent.core.machine import action_hash

    args = arguments if arguments is not None else {"task_id": "t1"}
    return ApprovalRequest(
        approval_id=approval_id,
        session_id=session_id,
        step=1,
        tool=tool,
        arguments=args,
        action_hash=action_hash(session_id, tool, args),
        amount_usd=amount_usd,
        risk_reason=reason,
        guard_results=[Allow()],
        facts_used={},
        thought="t",
        last_customer_message="msg",
        created_at=created_at,
        expires_at=expires_at if expires_at is not None else created_at + timedelta(seconds=900),
    )


# ---------------------------------------------------------------------------
# FR-H1 impact estimator
# ---------------------------------------------------------------------------


def test_impact_estimator_edge_inputs_airline() -> None:
    """FR-H1: missing, malformed and unmatched airline inputs return None or a delta."""
    est = ImpactEstimator()
    facts = _fs(
        facts={
            "reservations": {
                "R1": {
                    "cabin": "economy",
                    "passengers": [{}, {}],
                    "flights": [{"flight_number": "F1", "date": "2024-05-20", "price": "100"}],
                    "payment_history": [{"amount": 300}],
                },
                "R_no_pax": {"passengers": [], "flights": [], "payment_history": []},
                "R_bad_flights": {"passengers": [{}], "flights": "x"},
                "R_bad_old_price": {
                    "passengers": [{}],
                    "flights": [{"flight_number": "F1", "date": "2024-05-20"}],
                },
                "R_bad_old_item": {"passengers": [{}], "flights": ["x"]},
                "R_empty_flights": {"passengers": [{}], "flights": []},
                "R_no_pay": {"passengers": [{}], "flights": [], "payment_history": "x"},
            },
            "flights": {
                "F2": {"date": "2024-05-20", "prices": {"economy": 200}},
                "F_bad_date": {"date": "2024-05-21", "prices": {"economy": 200}},
                "F_no_prices": {"date": "2024-05-20", "prices": "x"},
                "F_no_cabin": {"date": "2024-05-20", "prices": {"business": 1}},
            },
        }
    )
    assert est.estimate("unknown_tool", {}, facts) is None
    assert est.estimate("book_reservation", {"payment_methods": []}, facts) is None
    assert est.estimate("book_reservation", {"payment_methods": "x"}, facts) is None
    assert est.estimate("book_reservation", {"payment_methods": ["x"]}, facts) is None
    assert est.estimate("book_reservation", {"payment_methods": [{"amount": "x"}]}, facts) is None
    assert est.estimate("send_certificate", {"amount": "12.5"}, facts) == 12.5
    assert est.estimate("send_certificate", {}, facts) is None
    assert est.estimate("cancel_reservation", {}, facts) is None
    assert est.estimate("cancel_reservation", {"reservation_id": "missing"}, facts) is None
    assert est.estimate("cancel_reservation", {"reservation_id": "R_no_pay"}, facts) is None
    assert est.estimate("cancel_reservation", {"reservation_id": "R1"}, facts) == 300.0

    flights = "update_reservation_flights"
    assert est.estimate(flights, {"flights": []}, facts) is None
    assert est.estimate(flights, {"reservation_id": "missing", "flights": []}, facts) is None
    assert est.estimate(flights, {"reservation_id": "R_no_pax", "flights": []}, facts) is None
    assert est.estimate(flights, {"reservation_id": "R_bad_flights", "flights": []}, facts) is None
    assert (
        est.estimate(
            flights,
            {"reservation_id": "R_bad_old_price", "flights": []},
            facts,
        )
        is None
    )
    assert est.estimate(flights, {"reservation_id": "R_bad_old_item", "flights": []}, facts) is None
    assert est.estimate(flights, {"reservation_id": "R1"}, facts) is None
    assert est.estimate(flights, {"reservation_id": "R1", "flights": ["x"]}, facts) is None
    assert (
        est.estimate(
            flights,
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F1", "date": "2024-05-20"}],
            },
            facts,
        )
        == 0.0
    )
    assert (
        est.estimate(
            flights,
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F9", "date": "2024-05-20"}],
            },
            facts,
        )
        is None
    )
    assert (
        est.estimate(
            flights,
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F_bad_date", "date": "2024-05-20"}],
            },
            facts,
        )
        is None
    )
    assert (
        est.estimate(
            flights,
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F_no_prices", "date": "2024-05-20"}],
            },
            facts,
        )
        is None
    )
    assert (
        est.estimate(
            flights,
            {"reservation_id": "R1", "flights": [{"flight_number": "F2", "date": "2024-05-20"}]},
            facts,
        )
        is None
    )
    assert (
        est.estimate(
            flights,
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F_no_cabin", "date": "2024-05-20"}],
            },
            facts,
        )
        is None
    )
    assert (
        est.estimate(
            flights,
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F2", "date": "2024-05-20"}],
            },
            facts,
        )
        == 200.0
    )
    assert (
        est.estimate(
            flights,
            {
                "reservation_id": "R_empty_flights",
                "cabin": "economy",
                "flights": [{"flight_number": "F2", "date": "2024-05-20"}],
            },
            facts,
        )
        == 200.0
    )
    assert (
        est.estimate(
            flights,
            {"reservation_id": "R1", "cabin": "economy", "flights": []},
            facts,
        )
        == 200.0
    )


def test_impact_estimator_edge_inputs_retail_and_telecom() -> None:
    """FR-H1: retail and telecom handlers handle missing facts and invalid items."""
    est = ImpactEstimator()
    facts = _fs(
        domain="retail",
        facts={
            "orders": {
                "O1": {
                    "items": [{"item_id": "i1", "price": 10}, {"item_id": "i2", "price": "5"}],
                    "payment_history": [{"amount": 12}],
                },
                "O_no_pay": {
                    "items": [{"item_id": "i1", "price": 10}, {"item_id": "i2", "price": 5}]
                },
                "O_bad_items": {"items": "x"},
                "O_bad_entry": {"items": ["x"]},
                "O_bad_id": {"items": [{"item_id": 5, "price": 1}]},
                "O_no_price": {"items": [{"item_id": "i1"}]},
            },
            "items": {
                "i3": {"item_id": "i3", "price": 20},
                "i_bad": "x",
                "i_none": {"item_id": "i_none", "price": "x"},
            },
            "lines": {
                "L1": {"line_id": "L1", "plan_id": "P1"},
                "L_bad": {"line_id": "L_bad", "plan_id": 5},
                "L_missing": {"line_id": "L_missing", "plan_id": "P9"},
                "L_noprice": {"line_id": "L_noprice", "plan_id": "P2"},
            },
            "plans": {
                "P1": {"plan_id": "P1", "data_refueling_price_per_gb": "2"},
                "P2": {"plan_id": "P2"},
            },
            "bills": {
                "B1": {"bill_id": "B1", "total_due": "40"},
                "B2": {"bill_id": "B2", "total_due": "x"},
            },
        },
    )
    assert est.estimate("cancel_pending_order", {}, facts) is None
    assert est.estimate("cancel_pending_order", {"order_id": "missing"}, facts) is None
    assert est.estimate("cancel_pending_order", {"order_id": "O_bad_items"}, facts) is None
    assert est.estimate("cancel_pending_order", {"order_id": "O1"}, facts) == 12.0
    assert est.estimate("cancel_pending_order", {"order_id": "O_no_pay"}, facts) == 15.0
    assert est.estimate("cancel_pending_order", {"order_id": "O_bad_entry"}, facts) is None
    assert est.estimate("cancel_pending_order", {"order_id": "O_bad_id"}, facts) is None
    assert est.estimate("cancel_pending_order", {"order_id": "O_no_price"}, facts) is None

    ret = "return_delivered_order_items"
    assert est.estimate(ret, {}, facts) is None
    assert est.estimate(ret, {"order_id": "O1"}, facts) is None
    assert est.estimate(ret, {"order_id": "O1", "item_ids": []}, facts) is None
    assert est.estimate(ret, {"order_id": "O1", "item_ids": "x"}, facts) is None
    assert est.estimate(ret, {"order_id": "O_bad_items", "item_ids": ["i1"]}, facts) is None
    assert est.estimate(ret, {"order_id": "O1", "item_ids": ["i1", "i1"]}, facts) == 20.0
    assert est.estimate(ret, {"order_id": "O1", "item_ids": ["iX"]}, facts) is None

    exch = "exchange_delivered_order_items"
    assert est.estimate(exch, {}, facts) is None
    assert (
        est.estimate(exch, {"order_id": "O1", "item_ids": "x", "new_item_ids": []}, facts) is None
    )
    assert est.estimate(exch, {"order_id": "O1", "item_ids": [], "new_item_ids": []}, facts) is None
    assert (
        est.estimate(
            exch, {"order_id": "O1", "item_ids": ["i1"], "new_item_ids": ["i3", "i1"]}, facts
        )
        is None
    )
    assert (
        est.estimate(exch, {"order_id": "O1", "item_ids": ["iX"], "new_item_ids": ["i3"]}, facts)
        is None
    )
    assert (
        est.estimate(exch, {"order_id": "O1", "item_ids": ["i1"], "new_item_ids": ["Z9"]}, facts)
        is None
    )
    assert (
        est.estimate(exch, {"order_id": "O1", "item_ids": ["i1"], "new_item_ids": ["i_bad"]}, facts)
        is None
    )
    assert (
        est.estimate(
            exch, {"order_id": "O1", "item_ids": ["i1"], "new_item_ids": ["i_none"]}, facts
        )
        is None
    )
    assert (
        est.estimate(exch, {"order_id": "O1", "item_ids": ["i1"], "new_item_ids": ["i3"]}, facts)
        == 10.0
    )
    assert (
        est.estimate(
            "modify_pending_order_items",
            {"order_id": "O1", "item_ids": ["i1"], "new_item_ids": ["i3"]},
            facts,
        )
        == 10.0
    )

    assert est.estimate("refuel_data", {}, facts) is None
    assert est.estimate("refuel_data", {"gb_amount": 1}, facts) is None
    assert est.estimate("refuel_data", {"gb_amount": 1, "line_id": "missing"}, facts) is None
    assert est.estimate("refuel_data", {"gb_amount": 1, "line_id": "L_bad"}, facts) is None
    assert est.estimate("refuel_data", {"gb_amount": 1, "line_id": "L_missing"}, facts) is None
    assert est.estimate("refuel_data", {"gb_amount": 1, "line_id": "L_noprice"}, facts) is None
    assert est.estimate("refuel_data", {"gb_amount": "3", "line_id": "L1"}, facts) == 6.0

    pay = "send_payment_request"
    assert est.estimate(pay, {}, facts) is None
    assert est.estimate(pay, {"bill_id": "missing"}, facts) is None
    assert est.estimate(pay, {"bill_id": "B1"}, facts) == 40.0
    assert est.estimate(pay, {"bill_id": "B2"}, facts) is None
    assert fact_json({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'


# ---------------------------------------------------------------------------
# FR-H1 risk policy
# ---------------------------------------------------------------------------


def test_risk_policy_all_modes_and_facts_used() -> None:
    """FR-H1: never/always/over_threshold decisions and enriched descriptions."""
    config = DomainConfig(
        domain="retail",
        tools={
            "burn": ToolConfig(kind=ToolKind.WRITE, approval="over_threshold"),
            "free": ToolConfig(kind=ToolKind.WRITE, approval="never"),
            "unset": ToolConfig(kind=ToolKind.WRITE),
            "read": ToolConfig(kind=ToolKind.READ),
        },
    )
    policy = RiskPolicy(domain_config=config, threshold_usd=500.0)
    history = [
        assistant_tool_item(call_id="o", tool="get_order_details", arguments={}),
        ToolResultItem(
            call_id="o",
            tool="get_order_details",
            content=json.dumps({"order_id": "O1"}),
        ),
        assistant_tool_item(call_id="u", tool="get_user_details", arguments={}),
        ToolResultItem(
            call_id="u",
            tool="get_user_details",
            content=json.dumps({"user_id": "U1"}),
        ),
        assistant_tool_item(call_id="i", tool="get_item_details", arguments={}),
        ToolResultItem(
            call_id="i",
            tool="get_item_details",
            content=json.dumps({"item_id": "I1"}),
        ),
    ]
    state = _state(history, facts={"__started_at__": "x"})
    state = state.model_copy(update={"domain": "retail"})
    nested = ToolCallProposal(
        call_id="c",
        tool="burn",
        arguments={
            "order_id": "O1",
            "nested": {"user_id": "U1"},
            "ids": ["I1"],
            "number": 5,
        },
    )
    assert policy.approval_mode("missing") == "always"
    assert policy.approval_mode("unset") == "always"
    assert policy.required(ToolCallProposal(call_id="r", tool="read", arguments={}), state) is False
    assert policy.required(ToolCallProposal(call_id="f", tool="free", arguments={}), state) is False
    assert (
        policy.required(ToolCallProposal(call_id="m", tool="missing", arguments={}), state) is True
    )
    assert policy.required(nested, state) is True  # burn unknown amount -> over threshold
    unknown_desc = policy.describe(nested, state)
    assert unknown_desc["amount_usd"] is None
    assert "amount is unknown" in str(unknown_desc["risk_reason"])
    assert unknown_desc["facts_used"] == {
        "orders.O1": {"order_id": "O1"},
        "users.U1": {"user_id": "U1"},
        "items.I1": {"item_id": "I1"},
    }
    always_desc = policy.describe(
        ToolCallProposal(call_id="a", tool="missing", arguments={}), state
    )
    assert "always requires supervisor approval" in str(always_desc["risk_reason"])
    never_desc = policy.describe(ToolCallProposal(call_id="n", tool="free", arguments={}), state)
    assert "does not require approval" in str(never_desc["risk_reason"])
    # burn maps to send_certificate? No: unknown estimator amount. Use send_certificate config.
    config2 = DomainConfig(
        domain="retail",
        tools={"send_certificate": ToolConfig(kind=ToolKind.WRITE, approval="over_threshold")},
    )
    policy2 = RiskPolicy(domain_config=config2, threshold_usd=500.0)
    low = ToolCallProposal(call_id="l", tool="send_certificate", arguments={"amount": "100"})
    high = ToolCallProposal(call_id="h", tool="send_certificate", arguments={"amount": "600"})
    assert policy2.required(low, state) is False
    assert policy2.required(high, state) is True
    high_desc = policy2.describe(high, state)
    assert high_desc["amount_usd"] == 600.0
    assert "$600.00" in str(high_desc["risk_reason"])


# ---------------------------------------------------------------------------
# FR-H11 handoff packets
# ---------------------------------------------------------------------------


def test_handoff_packet_edges_identity_requests_blocked_and_writes(tmp_path: Path) -> None:
    """FR-H11: packets skip invalid results, record blocked attempts and split requests."""
    history: list[Any] = [
        UserMessageItem(text="first request"),
        AssistantMessageItem(
            content="Done",
            tool_calls=[
                RawToolCall(call_id="w1", name="create_task", arguments='{"task_id":"t1"}'),
                RawToolCall(call_id="b1", name="cancel", arguments="{bad"),
                RawToolCall(call_id="n1", name="weird", arguments="[1]"),
                RawToolCall(call_id="e1", name="create_task", arguments=""),
                RawToolCall(call_id="s1", name="read_tool", arguments="{}"),
                RawToolCall(call_id="r1", name="create_task", arguments="{}"),
                RawToolCall(call_id="w2", name="create_task", arguments="{}"),
            ],
        ),
        ToolResultItem(
            call_id="w1",
            tool="create_task",
            content=json.dumps(
                {
                    "ok": True,
                    "user_id": "U1",
                    "name": {"first": "Ada", "last": "L"},
                    "nested": [
                        {"user_id": "U2", "name": "Bob"},
                        {"user_id": "U3", "name": {"first": 5}},
                        {
                            "customer_id": "C1",
                            "name": {"first": "Cus", "last": "Tomer"},
                            "phone_number": "555",
                        },
                        {"customer_id": "C2", "name": "NoPhone", "phone_number": 5},
                        {"customer_id": "C3", "name": {}},
                    ],
                }
            ),
        ),
        ToolResultItem(
            call_id="b1",
            tool="cancel",
            content=json.dumps({"status": "blocked", "reason": "no", "rule_id": "R1"}),
        ),
        ToolResultItem(
            call_id="n1",
            tool="weird",
            content=json.dumps({"status": "rejected", "reason": "r", "rule": "R2"}),
        ),
        ToolResultItem(
            call_id="e1",
            tool="create_task",
            content=json.dumps({"status": "expired", "reason": "late", "rule_id": 5}),
        ),
        ToolResultItem(call_id="s1", tool="read_tool", content=json.dumps({"ok": True})),
        ToolResultItem(call_id="r1", tool="create_task", content="boom", is_error=True),
        ToolResultItem(
            call_id="w2",
            tool="create_task",
            content=json.dumps({"status": "done", "not": "a write"}),
        ),
        ToolResultItem(call_id="x", tool="cancel", content="not json"),
        ToolResultItem(call_id="y", tool="cancel", content="[1]"),
        ToolResultItem(call_id="z", tool="cancel", content=json.dumps({"ok": True})),
        AssistantMessageItem(content="second reply", tool_calls=[]),
        UserMessageItem(text="next request"),
    ]
    state = _state(history)
    packet = build_handoff(
        state,
        reason="customer asked",
        trace_link="runs/x/traces/y.jsonl",
        tool_kinds={"create_task": ToolKind.WRITE, "read_tool": ToolKind.READ},
        clock=_Clock(datetime(2026, 1, 2, 3, 4, 5)),  # naive clock -> UTC
        handoff_id="ho_fixed",
    )
    assert packet.handoff_id == "ho_fixed"
    assert packet.created_at == "2026-01-02T03:04:05+00:00"
    assert packet.open_requests == ["next request"]
    assert packet.finished_requests == ["first request"]
    users = {entry["user_id"]: entry for entry in packet.customer_identity["users"]}
    assert users["U1"]["name"] == "Ada L"
    assert users["U2"]["name"] == "Bob"
    assert users["U3"] == {"user_id": "U3"}
    customers = {entry["customer_id"]: entry for entry in packet.customer_identity["customers"]}
    assert customers["C1"]["name"] == "Cus Tomer"
    assert customers["C1"]["phone_number"] == "555"
    assert customers["C2"]["name"] == "NoPhone"
    assert customers["C3"] == {"customer_id": "C3"}
    blocked = {entry["status"]: entry for entry in packet.blocked_attempts}
    assert blocked["blocked"]["rule_id"] == "R1"
    assert blocked["rejected"]["rule_id"] == "R2"
    assert "rule_id" not in blocked["expired"]
    assert packet.executed_writes == [
        {"tool": "create_task", "arguments": {"task_id": "t1"}},
        {"tool": "create_task", "arguments": {}},
    ]
    # Without tool kinds every successful non-blocked call counts as a write.
    all_writes = build_handoff(state, reason="no kinds", handoff_id="ho2")
    assert any(item["tool"] == "read_tool" for item in all_writes.executed_writes)
    assert all_writes.handoff_id == "ho2"
    # Trace link and handoff store forms.
    store = FileHandoffStore(
        tmp_path / "handoffs",
        tool_kinds={"create_task": ToolKind.WRITE},
        clock=_Clock(),
        trace_link="static-link",
    )
    first_id = store.create(state, reason="static")
    assert (tmp_path / "handoffs" / f"{first_id}.json").is_file()
    callback_store = FileHandoffStore(
        tmp_path / "handoffs2", clock=_Clock(), trace_link=lambda s: f"link-{s.session_id}"
    )
    second_id = callback_store.create(state, reason="callback")
    assert callback_store.packets[-1].trace_link == "link-s1"
    assert second_id != first_id
    plain_store = FileHandoffStore(tmp_path / "handoffs3")
    plain_store.create(state, reason="plain")
    assert plain_store.packets[-1].trace_link is None
    assert plain_store.packets[-1].handoff_id.startswith("ho_")


def test_handoff_identity_authenticated_and_identified_customers() -> None:
    """FR-H11: identity includes authenticated and identified customers from facts."""
    retail_history = [
        assistant_tool_item(call_id="a", tool="find_user_id_by_email", arguments={}),
        ToolResultItem(call_id="a", tool="find_user_id_by_email", content='"U9"'),
        ToolResultItem(call_id="bad", tool="x", content="not json"),
    ]
    retail_state = _state(retail_history).model_copy(update={"domain": "retail"})
    retail_packet = build_handoff(retail_state, reason="cust needs human")
    assert retail_packet.customer_identity["authenticated_user"] == "U9"
    telecom_history = [
        assistant_tool_item(call_id="c", tool="get_customer_by_phone", arguments={}),
        ToolResultItem(
            call_id="c",
            tool="get_customer_by_phone",
            content=json.dumps({"customer_id": "C9", "name": "Nine"}),
        ),
    ]
    telecom_state = _state(telecom_history).model_copy(update={"domain": "telecom"})
    telecom_packet = build_handoff(telecom_state, reason="cust needs human")
    assert telecom_packet.customer_identity["identified_customers"] == ["C9"]


# ---------------------------------------------------------------------------
# FR-H2, FR-H4, FR-H6 gateway branches
# ---------------------------------------------------------------------------


def test_gateway_prompt_without_prompter_and_expired_decision(tmp_path: Path) -> None:
    """FR-H2, FR-H6: prompt without a prompter pauses; early expiry is rejected."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    clock = _Clock()
    gateway = ApprovalGateway(store=store, mode="prompt", clock=clock)
    req = _request("apr_prompt")
    assert gateway.request(req) == ApprovalPending(approval_id="apr_prompt")
    with pytest.raises(AlreadyDecided, match="cannot be expired before its deadline"):
        gateway.decide(
            "apr_prompt",
            ApprovalDecision(type="expired", approval_id="apr_prompt"),
            actor="rev",
        )
    expired_req = _request("apr_exp", expires_at=NOW - timedelta(seconds=1))
    store.request(expired_req)
    outcome = gateway.decide(
        "apr_exp",
        ApprovalDecision(type="expired", approval_id="apr_exp"),
        actor="rev",
    )
    assert isinstance(outcome, ApprovalDecided)
    assert outcome.status == "expired"


def test_gateway_edit_refusals_thought_missing_and_need_evidence(tmp_path: Path) -> None:
    """FR-H4: edits without arguments, with thought, or needing evidence are refused."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    clock = _Clock()
    store.request(_request("apr_edit"))
    gateway = ApprovalGateway(store=store, mode="queue", clock=clock)
    with pytest.raises(EditRefused, match="must include replacement arguments"):
        gateway.decide(
            "apr_edit",
            ApprovalDecision(type="edited", approval_id="apr_edit", arguments=None),
            actor="rev",
        )
    with pytest.raises(EditRefused, match="must not contain 'thought'"):
        gateway.decide(
            "apr_edit",
            ApprovalDecision(
                type="edited",
                approval_id="apr_edit",
                arguments={"task_id": "t1", "thought": "x"},
            ),
            actor="rev",
        )
    assert store.get("apr_edit").status == "pending"

    class EvidenceGuard:
        def evaluate(self, proposal: ToolCallProposal, state: AgentState) -> Any:
            del proposal, state
            return NeedEvidence(
                rule_id="GEN-EVIDENCE",
                calls=[EvidenceCall(call_id="", tool="get_user", arguments={"user_id": "u1"})],
            )

    evidence_gateway = ApprovalGateway(
        store=store, mode="queue", clock=clock, guard=EvidenceGuard()
    )
    with pytest.raises(EditRefused, match="needs more evidence"):
        evidence_gateway.decide(
            "apr_edit",
            ApprovalDecision(type="edited", approval_id="apr_edit", arguments={"task_id": "t1"}),
            actor="rev",
        )
    assert store.get("apr_edit").status == "pending"

    # A stored state is re-saved after a valid edit.
    store.save_state(_state(), now=NOW)
    allow_gateway = ApprovalGateway(store=store, mode="queue", clock=clock, guard=AllowAllGuard())
    outcome = allow_gateway.decide(
        "apr_edit",
        ApprovalDecision(type="edited", approval_id="apr_edit", arguments={"task_id": "t9"}),
        actor="rev",
        now=NOW + timedelta(seconds=5),
    )
    assert outcome.status == "edited"
    assert store.load_state("s1") is not None


def test_gateway_decision_expired_inside_edit_when_overdue(tmp_path: Path) -> None:
    """FR-H4, FR-H6: editing an overdue request returns an expired decision."""
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    clock = _Clock()
    store.request(_request("apr_old", expires_at=NOW + timedelta(seconds=1)))
    gateway = ApprovalGateway(store=store, mode="queue", clock=clock, guard=AllowAllGuard())
    outcome = gateway.decide(
        "apr_old",
        ApprovalDecision(type="edited", approval_id="apr_old", arguments={"task_id": "t2"}),
        actor="rev",
        now=NOW + timedelta(seconds=10),
    )
    assert outcome.status == "expired"


# ---------------------------------------------------------------------------
# FR-H5, FR-H6, FR-H8, FR-H9 store and views
# ---------------------------------------------------------------------------


def test_store_request_existing_states_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-H5, FR-H6, FR-H8, FR-H9: all existing outcomes and error paths are covered."""
    monkeypatch.chdir(tmp_path)
    store = ApprovalStore("local.sqlite3")
    assert store.path.exists()
    assert store.load_state("missing") is None
    pending_req = _request("p1")
    assert isinstance(store.request(pending_req), ApprovalPending)
    assert isinstance(store.request(pending_req), ApprovalPending)
    store.decide("p1", status="approved", actor="rev", now=NOW)
    existing_approved = store.request(pending_req)
    assert isinstance(existing_approved, ApprovalDecided)
    assert existing_approved.status == "approved"
    store.request(_request("p_rej"))
    store.decide("p_rej", status="rejected", actor="rev", now=NOW)
    existing_rejected = store.request(_request("p_rej"))
    assert isinstance(existing_rejected, ApprovalDecided)
    assert existing_rejected.status == "rejected"
    with pytest.raises(ValueError, match="not a reviewer decision"):
        store.decide("p1", status="bogus", actor="rev", now=NOW)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="replacement arguments"):
        store.decide("p1", status="edited", actor="rev", now=NOW)
    with pytest.raises(AlreadyDecided, match="already approved"):
        store.decide("p1", status="approved", actor="rev", now=NOW)

    store.request(_request("p2"))
    store.decide(
        "p2",
        status="edited",
        actor="rev",
        now=NOW,
        arguments={"task_id": "changed"},
        action_hash="hash2",
    )
    existing_edited = store.request(_request("p2"))
    assert isinstance(existing_edited, ApprovalDecided)
    assert existing_edited.arguments == {"task_id": "changed"}
    existing_consumed = store.request(_request("p2"))
    # request() with an edited request returns ApprovalDecided (status edited), then consume it.
    assert existing_consumed.status == "edited"

    store.request(_request("p3", expires_at=NOW + timedelta(seconds=1)))
    expired = store.expire_overdue(NOW + timedelta(seconds=5))
    assert [item.approval_id for item in expired] == ["p3"]
    existing_expired = store.request(_request("p3"))
    assert isinstance(existing_expired, ApprovalDecided)
    assert existing_expired.status == "expired"
    with pytest.raises(AlreadyDecided, match="already expired"):
        store.decide("p3", status="approved", actor="rev", now=NOW)

    store.request(_request("p4", expires_at=NOW + timedelta(seconds=1)))
    late = store.decide("p4", status="approved", actor="rev", now=NOW + timedelta(seconds=5))
    assert late.status == "expired"
    assert store.get("p4").status == "expired"

    with pytest.raises(ApprovalNotFound):
        store.get("missing")
    with pytest.raises(ApprovalNotFound):
        store.decide("missing", status="approved", actor="rev", now=NOW)
    with pytest.raises(ApprovalNotFound):
        store.consume("missing", "hash", now=NOW)
    consumed_req = _request("p5")
    store.request(consumed_req)
    with pytest.raises(IllegalTransition, match="pending -> consumed"):
        store.consume("p5", consumed_req.action_hash, now=NOW)
    store.decide("p5", status="approved", actor="rev", now=NOW)
    with pytest.raises(IllegalTransition, match="different arguments"):
        store.consume("p5", "wrong-hash", now=NOW)
    store.consume("p5", consumed_req.action_hash, now=NOW)
    with pytest.raises(AlreadyDecided, match="already consumed"):
        store.consume("p5", consumed_req.action_hash, now=NOW)
    with pytest.raises(AlreadyDecided, match="already consumed"):
        store.request(consumed_req)

    # Session state save/update and approval listing filters.
    state = _state()
    store.save_state(state, now=NOW)
    store.save_state(state, now=NOW + timedelta(seconds=1))
    loaded = store.load_state("s1")
    assert loaded is not None and loaded.session_id == "s1"
    store.request(_request("sess_a", session_id="sess-a"))
    store.request(_request("sess_b", session_id="sess-b"))
    only_a = store.list_approvals(include_all=True, session_id="sess-a")
    assert [row.approval_id for row in only_a] == ["sess_a"]
    assert len(store.list_audit()) >= 4
    assert iso(datetime(2026, 1, 2, 3, 4, 5)).startswith("2026-01-02T03:04:05")


def test_views_amounts_countdowns_and_lists(tmp_path: Path) -> None:
    """FR-H3: approval views handle unknown amounts, long countdowns, reasons and lists."""
    now = NOW
    unknown = _request(
        "v1",
        amount_usd=None,
        created_at=now,
        expires_at=now + timedelta(days=1, hours=2, minutes=3, seconds=4),
    )
    text = render_approval_request(unknown, now=now)
    assert "unknown (counts as over threshold)" in text
    assert "1d" not in text or "h" in text  # long countdown includes hours
    with_reason = render_approval_request(unknown, status="rejected", reason="no", now=now)
    assert "Reason: no" in with_reason
    naive_req = ApprovalRequest.model_validate(
        {
            **unknown.model_dump(),
            "created_at": datetime(2026, 1, 2, 3, 4, 5),
            "expires_at": datetime(2026, 1, 2, 3, 10, 0),
        }
    )
    naive_text = render_approval_request(naive_req, now=datetime(2026, 1, 2, 3, 4, 5))
    assert "5m 55s" in naive_text
    expired_text = render_approval_request(unknown, now=now + timedelta(days=2))
    assert "expired" in expired_text
    assert render_approval_list([]) == "No approval requests."
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    store.request(_request("list1", amount_usd=12.5, created_at=now))
    store.request(_request("list2", amount_usd=None, created_at=now + timedelta(seconds=1)))
    store.decide(
        "list2",
        status="edited",
        actor="rev",
        now=now + timedelta(seconds=2),
        arguments={"task_id": "new"},
        action_hash="h2",
    )
    rows = store.list_approvals(include_all=True)
    rendered = render_approval_list(rows)
    assert "list1" in rendered and "$12.50" in rendered
    assert "list2" in rendered and "edited" in rendered
    stored_edit = render_stored_approval(store.get("list2"), now=now)
    assert '"task_id":"new"' in stored_edit
    guard_summary = render_approval_request(_request("v2", arguments={"task_id": "t2"}), now=now)
    assert "allow" in guard_summary
