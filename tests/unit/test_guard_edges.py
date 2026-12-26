"""Edge-branch coverage for guard facts, limits, grounding, semantic and rules.

Covers FR-G3, FR-G6, FR-G8, FR-G11, FR-G16.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from careagent.config import DomainConfig, LimitsConfig, ToolConfig
from careagent.core.history import assistant_tool_item
from careagent.core.models import (
    AgentState,
    Allow,
    AssistantMessageItem,
    Block,
    ConfirmationState,
    Counters,
    FactStoreData,
    LLMReply,
    LLMRequest,
    NeedEvidence,
    RawToolCall,
    ToolCallProposal,
    ToolKind,
    ToolResultItem,
    Usage,
    UserMessageItem,
)
from careagent.guard.engine import GuardEngine
from careagent.guard.facts import FactStore, build_fact_store, normalize_id, to_number
from careagent.guard.grounding import id_arguments, ungrounded_ids
from careagent.guard.limits import (
    EVIDENCE_CAP,
    check_limits,
    identical_successful_reads,
    read_repeat_hint,
    session_limit_reason,
)
from careagent.guard.rules.airline import AIRLINE_RULES
from careagent.guard.rules.base import RuleContext, allow, block, ev, need
from careagent.guard.rules.retail import check_auth, check_ownership
from careagent.guard.rules.telecom import (
    check_bill_overdue,
    check_identified,
    check_refuel_max,
    check_resume_contract,
    check_resume_overdue,
)
from careagent.guard.semantic import SemanticChecker, action_is_high_risk, semantic_payload

NOW = datetime(2024, 5, 15, 15, 0, 0, tzinfo=UTC)


class _Clock:
    def __init__(self, now: datetime = NOW) -> None:
        self._now = now

    def now(self) -> datetime:
        return self._now


def _fs(
    *,
    domain: str = "airline",
    facts: dict[str, Any] | None = None,
    customer_texts: list[str] | None = None,
    tool_texts: list[str] | None = None,
) -> FactStore:
    return FactStore(
        domain=domain,
        facts=dict(facts or {}),
        customer_texts=list(customer_texts or []),
        tool_texts=list(tool_texts or []),
    )


def _ctx(
    domain: str,
    tool: str,
    arguments: dict[str, Any],
    facts: FactStore | None = None,
    *,
    policy_time: datetime | None = NOW,
) -> RuleContext:
    state = AgentState(
        session_id="s",
        domain=domain,
        history=[],
        facts=FactStoreData(),
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )
    return RuleContext(
        domain=domain,
        tool=tool,
        arguments=arguments,
        facts=facts if facts is not None else _fs(domain=domain),
        state=state,
        policy_time=policy_time,
    )


# ---------------------------------------------------------------------------
# FR-G3 facts
# ---------------------------------------------------------------------------


def test_to_number_and_fact_store_accessors_edges() -> None:
    """FR-G3: scalar coercion, text checks and missing/non-dict facts are safe."""
    assert to_number(True) is None
    assert to_number(None) is None
    assert to_number("abc") is None
    assert to_number(" 3.5 ") == 3.5
    assert to_number(4) == 4.0
    assert to_number([1]) is None
    assert normalize_id("A#b-1") == "ab1"
    store = _fs(
        facts={
            "reservations": "not-a-dict",
            "flight_status": {"F1|2024-05-20": 5},
            "customer_bills": {"C1": "nope", "C2": ["bad", {"bill_id": "b"}]},
            "authenticated_user": 5,
            "identified_customers": "C1",
            "users": {"u1": "bad"},
        },
        customer_texts=["my id is C1"],
        tool_texts=["F1 flies"],
    )
    assert store.table("reservations") == {}
    assert store.table("missing") == {}
    assert store.reservation("R1") is None
    assert store.user("u1") is None
    assert store.order("O1") is None
    assert store.customer("C1") is None
    assert store.line("L1") is None
    assert store.bill("B1") is None
    assert store.plan("P1") is None
    assert store.flight("F1") is None
    assert store.flight_status("F1", "2024-05-20") is None
    assert store.customer_bills("C1") is None
    assert store.customer_bills("C2") == [{"bill_id": "b"}]
    assert store.customer_bills("missing") is None
    assert store.data_usage("L1") is None
    assert store.authenticated_user is None
    assert store.identified_customers == []
    assert store.text_seen("") is False
    assert store.text_seen("___") is False
    assert store.text_seen("C1") is True
    assert store.customer_stated("F1") is False
    assert store.customer_stated("") is False


def test_build_fact_store_airline_branches() -> None:
    """FR-G3: airline reads, nested flight results and writes update/invalidate facts."""
    history: list[Any] = [
        UserMessageItem(text="please help"),
        assistant_tool_item(call_id="bad", tool="get_reservation_details", arguments={}),
        ToolResultItem(call_id="bad", tool="get_reservation_details", content="{bad json"),
        assistant_tool_item(
            call_id="r1", tool="get_reservation_details", arguments={"reservation_id": "R1"}
        ),
        ToolResultItem(
            call_id="r1",
            tool="get_reservation_details",
            content=json.dumps({"reservation_id": "R1", "cabin": "economy"}),
        ),
        assistant_tool_item(call_id="u1", tool="get_user_details", arguments={"user_id": "U1"}),
        ToolResultItem(
            call_id="u1",
            tool="get_user_details",
            content=json.dumps({"user_id": "U1", "name": "A"}),
        ),
        assistant_tool_item(call_id="s1", tool="search_direct_flight", arguments={"origin": "SFO"}),
        ToolResultItem(
            call_id="s1",
            tool="search_direct_flight",
            content=json.dumps(
                [
                    {
                        "flight_number": "F1",
                        "origin": "SFO",
                        "destination": "JFK",
                        "prices": {"economy": 100},
                        "date": "2024-05-20",
                    },
                    [{"flight_number": "F2", "origin": "JFK", "destination": "LAX"}],
                    "ignored",
                    {"flight_number": "FX"},
                ]
            ),
        ),
        assistant_tool_item(
            call_id="st",
            tool="get_flight_status",
            arguments={"flight_number": "F1", "date": "2024-05-20"},
        ),
        ToolResultItem(call_id="st", tool="get_flight_status", content='"On time"'),
        assistant_tool_item(call_id="ap", tool="list_all_airports", arguments={}),
        ToolResultItem(
            call_id="ap",
            tool="list_all_airports",
            content=json.dumps([{"iata": "SFO"}, {"iata": 5}, "x"]),
        ),
        assistant_tool_item(call_id="err", tool="get_reservation_details", arguments={}),
        ToolResultItem(call_id="err", tool="get_reservation_details", content="x", is_error=True),
        assistant_tool_item(
            call_id="w1",
            tool="update_reservation_baggages",
            arguments={"reservation_id": "R1"},
        ),
        ToolResultItem(call_id="w1", tool="update_reservation_baggages", content="not json"),
        assistant_tool_item(call_id="cert", tool="send_certificate", arguments={}),
        ToolResultItem(call_id="cert", tool="send_certificate", content="{}"),
        assistant_tool_item(
            call_id="w2",
            tool="book_reservation",
            arguments={"reservation_id": "R9"},
        ),
        ToolResultItem(
            call_id="w2",
            tool="book_reservation",
            content=json.dumps({"reservation_id": "R9", "reservation_id2": "x"}),
        ),
        AssistantMessageItem(
            content=None, tool_calls=[RawToolCall(call_id="bad2", name="x", arguments="[1, 2]")]
        ),
        ToolResultItem(call_id="bad2", tool="x", content="[]"),
    ]
    store = build_fact_store(history, "airline")
    assert store.user_message_count == 1
    assert store.flight("F1") == {
        "origin": "SFO",
        "destination": "JFK",
        "prices": {"economy": 100},
        "date": "2024-05-20",
    }
    assert store.flight("F2") == {"origin": "JFK", "destination": "LAX"}
    assert store.flight_status("F1", "2024-05-20") == "On time"
    assert store.facts["airports"] == ["SFO"]
    # The first write invalidates reservations/users; the second stores R9.
    assert store.reservation("R1") is None
    assert store.reservation("R9") == {"reservation_id": "R9", "reservation_id2": "x"}


def test_build_fact_store_retail_and_telecom_branches() -> None:
    """FR-G3, FR-G5: retail and telecom result parsing and invalidation paths."""
    retail_history: list[Any] = [
        assistant_tool_item(call_id="o1", tool="get_order_details", arguments={"order_id": "O1"}),
        ToolResultItem(
            call_id="o1",
            tool="get_order_details",
            content=json.dumps({"order_id": "O1", "items": []}),
        ),
        assistant_tool_item(call_id="u1", tool="get_user_details", arguments={"user_id": "U1"}),
        ToolResultItem(
            call_id="u1",
            tool="get_user_details",
            content=json.dumps({"user_id": "U1"}),
        ),
        assistant_tool_item(call_id="auth", tool="find_user_id_by_email", arguments={}),
        ToolResultItem(call_id="auth", tool="find_user_id_by_email", content='"U1"'),
        assistant_tool_item(call_id="i1", tool="get_item_details", arguments={"item_id": "I1"}),
        ToolResultItem(
            call_id="i1",
            tool="get_item_details",
            content=json.dumps({"item_id": "I1", "price": 5}),
        ),
        assistant_tool_item(
            call_id="p1", tool="get_product_details", arguments={"product_id": "P1"}
        ),
        ToolResultItem(
            call_id="p1",
            tool="get_product_details",
            content=json.dumps(
                {"variants": {"a": {"item_id": "I2"}, "b": {"item_id": 5}, "c": "x"}}
            ),
        ),
        assistant_tool_item(call_id="w2", tool="cancel_pending_order", arguments={}),
        ToolResultItem(call_id="w2", tool="cancel_pending_order", content="null"),
        assistant_tool_item(
            call_id="w1", tool="modify_pending_order_items", arguments={"order_id": "O1"}
        ),
        ToolResultItem(
            call_id="w1",
            tool="modify_pending_order_items",
            content=json.dumps({"order_id": "O2"}),
        ),
    ]
    retail = build_fact_store(retail_history, "retail")
    assert retail.authenticated_user == "U1"
    assert retail.order("O1") is None  # invalidated by the write
    assert retail.user("U1") is None
    assert retail.table("items")["I2"] == {"item_id": "I2"}
    assert retail.order("O2") == {"order_id": "O2"}

    telecom_history: list[Any] = [
        assistant_tool_item(call_id="c1", tool="get_customer_by_id", arguments={}),
        ToolResultItem(
            call_id="c1",
            tool="get_customer_by_id",
            content=json.dumps({"customer_id": "C1", "name": "N"}),
        ),
        assistant_tool_item(call_id="c2", tool="get_customer_by_phone", arguments={}),
        ToolResultItem(call_id="c2", tool="get_customer_by_phone", content="null"),
        assistant_tool_item(call_id="c3", tool="get_customer_by_name", arguments={}),
        ToolResultItem(
            call_id="c3",
            tool="get_customer_by_name",
            content=json.dumps([{"customer_id": "C2", "name": "M"}, "x"]),
        ),
        assistant_tool_item(call_id="c4", tool="get_customer_by_name", arguments={}),
        ToolResultItem(
            call_id="c4",
            tool="get_customer_by_name",
            content=json.dumps({"customer_id": "C3", "name": "K"}),
        ),
        assistant_tool_item(call_id="d1", tool="get_details_by_id", arguments={}),
        ToolResultItem(
            call_id="d1",
            tool="get_details_by_id",
            content=json.dumps({"bill_id": "B1", "status": "Overdue"}),
        ),
        assistant_tool_item(call_id="d2", tool="get_details_by_id", arguments={}),
        ToolResultItem(
            call_id="d2",
            tool="get_details_by_id",
            content=json.dumps({"line_id": "L1"}),
        ),
        assistant_tool_item(
            call_id="b1", tool="get_bills_for_customer", arguments={"customer_id": "C1"}
        ),
        ToolResultItem(
            call_id="b1",
            tool="get_bills_for_customer",
            content=json.dumps([{"bill_id": "B2"}, "x"]),
        ),
        assistant_tool_item(call_id="du", tool="get_data_usage", arguments={"line_id": "L1"}),
        ToolResultItem(
            call_id="du", tool="get_data_usage", content=json.dumps({"line_id": "L1", "used": 1})
        ),
        assistant_tool_item(call_id="rw", tool="refuel_data", arguments={"line_id": "L1"}),
        ToolResultItem(
            call_id="rw",
            tool="refuel_data",
            content=json.dumps({"bill_id": "B3", "total_due": 9}),
        ),
        assistant_tool_item(call_id="sw", tool="resume_line", arguments={}),
        ToolResultItem(call_id="sw", tool="resume_line", content=json.dumps({"line_id": "L2"})),
        UserMessageItem(text="customer changed something"),
    ]
    telecom = build_fact_store(telecom_history, "telecom")
    # User message invalidates mutable telecom facts at the end.
    assert telecom.table("bills") == {}
    assert telecom.table("customers") == {}
    assert telecom.table("customer_bills") == {}
    assert telecom.table("lines") == {}
    assert telecom.table("data_usage") == {}
    # Before the last writes, customers, bills, lines and usage are parsed and stored.
    mid = build_fact_store(telecom_history[:-5], "telecom")
    assert mid.customer("C1") is not None
    assert mid.customer("C2") is not None
    assert mid.customer("C3") is not None
    assert mid.identified_customers == ["C1", "C2", "C3"]
    assert mid.bill("B1") == {"bill_id": "B1", "status": "Overdue"}
    assert mid.line("L1") == {"line_id": "L1"}
    assert mid.data_usage("L1") == {"line_id": "L1", "used": 1}
    assert mid.table("customer_bills") == {"C1": [{"bill_id": "B2"}]}
    # The final writes invalidate and store their own returned entities.
    after_refuel = build_fact_store(telecom_history[:-3], "telecom")
    assert after_refuel.bill("B3") == {"bill_id": "B3", "total_due": 9}
    assert after_refuel.table("lines") == {}
    telecom_only = build_fact_store(telecom_history[:-1], "telecom")
    assert telecom_only.table("customers") == {}
    assert telecom_only.table("bills") == {}
    assert telecom_only.line("L2") == {"line_id": "L2"}


# ---------------------------------------------------------------------------
# FR-G8 grounding
# ---------------------------------------------------------------------------


def test_grounding_nested_lists_and_empty_ids() -> None:
    """FR-G8: nested list arguments yield paths; empty and unseen IDs are handled."""
    args = {
        "items": [{"item_id": "I1"}, {"item_id": ["I2", 5]}],
        "id": "R1",
        "names": ["x"],
        "nested": {"reservation_id": "R2", "other": [{"user_id": "U1"}]},
    }
    pairs = list(id_arguments(args))
    assert ("items[0].item_id", "I1") in pairs
    assert ("items[1].item_id", "I2") in pairs
    assert ("id", "R1") in pairs
    assert ("nested.reservation_id", "R2") in pairs
    assert ("nested.other[0].user_id", "U1") in pairs
    seen = {"R1", "I1"}
    assert ungrounded_ids({"id": "R1", "x_id": "---", "y_id": "Z"}, lambda v: v in seen) == [
        ("y_id", "Z")
    ]


# ---------------------------------------------------------------------------
# FR-G11 limits
# ---------------------------------------------------------------------------


def test_check_limits_covers_llm_cost_time_and_repeat_failures() -> None:
    """FR-G11: session limits, invalid start times and repeated failures block correctly."""
    state = AgentState(
        session_id="s",
        domain="mock",
        history=[],
        facts=FactStoreData(),
        confirmation=ConfirmationState(),
        counters=Counters(llm_calls=5),
        usage=Usage(cost_usd=2.0),
    )
    proposal = ToolCallProposal(call_id="c1", tool="update_user", arguments={"user_id": "u1"})
    assert check_limits(proposal, state) is None
    llm_block = check_limits(
        proposal,
        state,
        llm_calls_per_session=5,
        usd_per_session=10.0,
        minutes_per_session=10,
        clock=_Clock(),
    )
    assert isinstance(llm_block, Block) and llm_block.rule_id == "LIMIT-LLM-CALLS"
    cost_state = state.model_copy(update={"counters": Counters(llm_calls=1)})
    cost_block = check_limits(proposal, cost_state, llm_calls_per_session=10, usd_per_session=2.0)
    assert isinstance(cost_block, Block) and cost_block.rule_id == "LIMIT-COST"
    unknown_cost = state.model_copy(
        update={"counters": Counters(llm_calls=1), "usage": Usage(cost_usd=None)}
    )
    assert check_limits(proposal, unknown_cost, usd_per_session=0.0) is None
    # Missing and malformed start time never trigger the time limit.
    assert (
        check_limits(
            proposal,
            cost_state,
            llm_calls_per_session=10,
            usd_per_session=100.0,
            minutes_per_session=1,
            clock=_Clock(),
        )
        is None
    )
    bad_start = cost_state.model_copy(
        update={"facts": FactStoreData(facts={"__started_at__": "not-a-date"})}
    )
    assert (
        check_limits(
            proposal,
            bad_start,
            llm_calls_per_session=10,
            usd_per_session=100.0,
            minutes_per_session=5,
            clock=_Clock(),
        )
        is None
    )
    old_start = cost_state.model_copy(
        update={
            "facts": FactStoreData(
                facts={"__started_at__": (NOW - timedelta(minutes=5)).isoformat()}
            )
        }
    )
    time_block = check_limits(
        proposal,
        old_start,
        llm_calls_per_session=10,
        usd_per_session=100.0,
        minutes_per_session=5,
        clock=_Clock(),
    )
    assert isinstance(time_block, Block) and time_block.rule_id == "LIMIT-TIME"

    failure_history = [
        assistant_tool_item(call_id="f1", tool="update_user", arguments={"user_id": "u1"}),
        ToolResultItem(call_id="f1", tool="update_user", content="boom", is_error=True),
    ]
    failed_state = state.model_copy(
        update={"history": failure_history, "counters": Counters(), "usage": Usage()}
    )
    failed = check_limits(proposal, failed_state, kinds={"update_user": ToolKind.WRITE})
    assert isinstance(failed, Block) and failed.rule_id == "LIMIT-REPEAT-FAILED"
    # A successful write after the failure clears the repeat block.
    write_history = [
        *failure_history,
        assistant_tool_item(call_id="w1", tool="other_write", arguments={}),
        ToolResultItem(call_id="w1", tool="other_write", content="ok"),
    ]
    after_write = state.model_copy(
        update={"history": write_history, "counters": Counters(), "usage": Usage()}
    )
    assert (
        check_limits(
            proposal,
            after_write,
            kinds={"update_user": ToolKind.WRITE, "other_write": ToolKind.WRITE},
        )
        is None
    )
    # Malformed arguments and non-dict argument JSON are tolerated.
    malformed_history = [
        AssistantMessageItem(
            content=None, tool_calls=[RawToolCall(call_id="bad", name="x", arguments="{bad")]
        ),
        AssistantMessageItem(
            content=None, tool_calls=[RawToolCall(call_id="list", name="y", arguments="[1]")]
        ),
        ToolResultItem(call_id="bad", tool="x", content="ok"),
        ToolResultItem(call_id="list", tool="y", content="ok"),
    ]
    malformed = state.model_copy(
        update={"history": malformed_history, "counters": Counters(), "usage": Usage()}
    )
    assert check_limits(proposal, malformed) is None
    assert identical_successful_reads(proposal, malformed) == 0
    assert read_repeat_hint(proposal, malformed, {}) is None
    assert read_repeat_hint(proposal, malformed, {"update_user": ToolKind.READ}) is None


def test_read_repeat_hint_and_session_limit_reason() -> None:
    """FR-G11: four identical reads yield a hint; session limit checks name the limit."""
    read_args = {"user_id": "u1"}
    history: list[Any] = []
    for index in range(4):
        history.append(
            assistant_tool_item(call_id=f"c{index}", tool="get_user", arguments=read_args)
        )
        history.append(ToolResultItem(call_id=f"c{index}", tool="get_user", content="{}"))
    state = AgentState(
        session_id="s",
        domain="mock",
        history=history,
        facts=FactStoreData(),
        confirmation=ConfirmationState(),
        counters=Counters(llm_calls=3),
        usage=Usage(cost_usd=1.0),
    )
    proposal = ToolCallProposal(call_id="p", tool="get_user", arguments=read_args)
    assert identical_successful_reads(proposal, state) == 4
    hint = read_repeat_hint(proposal, state, {"get_user": ToolKind.READ})
    assert hint is not None and "4 times" in hint
    assert read_repeat_hint(proposal, state, {"get_user": ToolKind.WRITE}) is None
    assert (
        session_limit_reason(
            state,
            llm_calls_per_session=3,
            usd_per_session=5.0,
            started_at=None,
            now=None,
            minutes_per_session=10,
        )
        == "llm_calls_per_session"
    )
    assert (
        session_limit_reason(
            state,
            llm_calls_per_session=10,
            usd_per_session=1.0,
            started_at=None,
            now=None,
            minutes_per_session=10,
        )
        == "usd_per_session"
    )
    unknown = state.model_copy(update={"usage": Usage(cost_usd=None)})
    assert (
        session_limit_reason(
            unknown,
            llm_calls_per_session=10,
            usd_per_session=1.0,
            started_at=None,
            now=None,
            minutes_per_session=10,
        )
        is None
    )
    assert (
        session_limit_reason(
            state,
            llm_calls_per_session=10,
            usd_per_session=5.0,
            started_at=NOW,
            now=NOW + timedelta(minutes=10),
            minutes_per_session=10,
        )
        == "minutes_per_session"
    )
    assert (
        session_limit_reason(
            state,
            llm_calls_per_session=10,
            usd_per_session=5.0,
            started_at=NOW,
            now=NOW + timedelta(minutes=1),
            minutes_per_session=10,
        )
        is None
    )
    assert EVIDENCE_CAP == 12


# ---------------------------------------------------------------------------
# FR-G16 semantic check
# ---------------------------------------------------------------------------


def test_semantic_checker_error_violation_without_colon_and_payload() -> None:
    """FR-G16: provider errors never block; VIOLATION lines block once; payload is traced."""
    state = AgentState(
        session_id="s",
        domain="airline",
        history=[],
        facts=FactStoreData(),
        confirmation=ConfirmationState(),
        counters=Counters(),
        usage=Usage(),
    )
    proposal = ToolCallProposal(
        call_id="c1",
        tool="cancel_reservation",
        arguments={"reservation_id": "R1"},
        thought="cancel",
    )

    def boom(request: LLMRequest) -> LLMReply:
        del request
        raise RuntimeError("provider down")

    assert SemanticChecker(complete=boom, model="m", policy="P").check(proposal, state) is None
    replies = [
        LLMReply(content="VIOLATION"),
        LLMReply(content="VIOLATION: not allowed"),
        LLMReply(content="OK: allowed"),
        LLMReply(content=None),
    ]

    def reply(request: LLMRequest) -> LLMReply:
        del request
        return replies.pop(0)

    checker = SemanticChecker(complete=reply, model="m", policy="P")
    first = checker.check(proposal, state)
    assert isinstance(first, Block) and "VIOLATION" in first.reason
    second = checker.check(proposal, state)
    assert isinstance(second, Block) and "not allowed" in second.reason
    assert checker.check(proposal, state) is None
    assert checker.check(proposal, state) is None
    request = checker.build_request(proposal, state)
    assert "<policy>" in request.messages[0]["content"]
    assert action_is_high_risk("cancel_reservation") is True
    assert action_is_high_risk("get_user_details") is False
    assert semantic_payload(LLMReply(content="OK", finish_reason="stop")) == {
        "content": "OK",
        "finish_reason": "stop",
    }


# ---------------------------------------------------------------------------
# FR-G6 retail/telecom/airline rule edge branches
# ---------------------------------------------------------------------------


def test_retail_auth_and_ownership_edges() -> None:
    """FR-G6: RET-AUTH blocks unauthenticated writes; RET-OWNERSHIP checks orders/users."""
    unauth = _ctx("retail", "cancel_pending_order", {"order_id": "O1"})
    assert isinstance(check_auth(unauth), Block)
    assert isinstance(check_ownership(unauth), Allow)
    authed_facts = _fs(
        domain="retail",
        facts={
            "authenticated_user": "U1",
            "orders": {
                "O1": {"order_id": "O1", "user_id": "U2"},
                "O2": {"order_id": "O2", "user_id": "U1"},
                "O3": {"order_id": "O3", "user_id": 5},
            },
        },
    )
    ok_auth = check_auth(_ctx("retail", "x", {}, authed_facts))
    assert isinstance(ok_auth, Allow)
    assert isinstance(check_ownership(_ctx("retail", "x", {"user_id": "U1"}, authed_facts)), Allow)
    assert isinstance(check_ownership(_ctx("retail", "x", {"user_id": "U2"}, authed_facts)), Block)
    assert isinstance(check_ownership(_ctx("retail", "x", {"order_id": 5}, authed_facts)), Allow)
    assert isinstance(check_ownership(_ctx("retail", "x", {"order_id": "O2"}, authed_facts)), Allow)
    assert isinstance(check_ownership(_ctx("retail", "x", {"order_id": "O3"}, authed_facts)), Allow)
    assert isinstance(check_ownership(_ctx("retail", "x", {"order_id": "O1"}, authed_facts)), Block)
    assert isinstance(
        check_ownership(_ctx("retail", "x", {"order_id": "O9"}, authed_facts)), NeedEvidence
    )
    assert isinstance(check_ownership(_ctx("retail", "x", {}, authed_facts)), Allow)


def test_telecom_rules_edges() -> None:
    """FR-G6: TEL-IDENTIFIED, BILL-OVERDUE, RESUME-* and REFUEL-MAX boundaries."""
    facts = _fs(
        domain="telecom",
        facts={
            "identified_customers": ["C1"],
            "bills": {
                "B1": {"bill_id": "B1", "status": "Overdue"},
                "B2": {"bill_id": "B2", "status": "Paid"},
                "B3": {"bill_id": "B3", "status": {"name": "Overdue"}},
                "B4": {"bill_id": "B4"},
            },
            "customer_bills": {
                "C1": [{"bill_id": "B1", "status": "Overdue"}],
                "C2": [{"bill_id": "B2", "status": "Paid"}],
            },
            "lines": {
                "L1": {"line_id": "L1", "contract_end_date": "2024-01-01T00:00:00"},
                "L2": {"line_id": "L2", "contract_end_date": "2025-01-01"},
                "L3": {"line_id": "L3", "contract_end_date": "bad"},
                "L4": {"line_id": "L4"},
            },
        },
    )
    assert isinstance(check_identified(_ctx("telecom", "x", {}, facts)), Allow)
    assert isinstance(check_identified(_ctx("telecom", "x", {"customer_id": "C1"}, facts)), Allow)
    assert isinstance(check_identified(_ctx("telecom", "x", {"customer_id": "C9"}, facts)), Block)
    assert isinstance(check_bill_overdue(_ctx("telecom", "send_payment_request", {}, facts)), Allow)
    assert isinstance(
        check_bill_overdue(_ctx("telecom", "send_payment_request", {"bill_id": "B1"}, facts)), Allow
    )
    assert isinstance(
        check_bill_overdue(_ctx("telecom", "send_payment_request", {"bill_id": "B3"}, facts)), Allow
    )
    assert isinstance(
        check_bill_overdue(_ctx("telecom", "send_payment_request", {"bill_id": "B2"}, facts)), Block
    )
    assert isinstance(
        check_bill_overdue(_ctx("telecom", "send_payment_request", {"bill_id": "B4"}, facts)), Block
    )
    assert isinstance(
        check_bill_overdue(_ctx("telecom", "send_payment_request", {"bill_id": "B9"}, facts)),
        NeedEvidence,
    )
    assert isinstance(check_resume_overdue(_ctx("telecom", "resume_line", {}, facts)), Allow)
    assert isinstance(
        check_resume_overdue(_ctx("telecom", "resume_line", {"customer_id": "C1"}, facts)), Block
    )
    assert isinstance(
        check_resume_overdue(_ctx("telecom", "resume_line", {"customer_id": "C2"}, facts)), Allow
    )
    assert isinstance(
        check_resume_overdue(_ctx("telecom", "resume_line", {"customer_id": "C9"}, facts)),
        NeedEvidence,
    )
    assert isinstance(check_resume_contract(_ctx("telecom", "resume_line", {}, facts)), Allow)
    assert isinstance(
        check_resume_contract(_ctx("telecom", "resume_line", {"line_id": "L1"}, facts)), Block
    )
    assert isinstance(
        check_resume_contract(_ctx("telecom", "resume_line", {"line_id": "L2"}, facts)), Allow
    )
    assert isinstance(
        check_resume_contract(_ctx("telecom", "resume_line", {"line_id": "L3"}, facts)), Allow
    )
    assert isinstance(
        check_resume_contract(_ctx("telecom", "resume_line", {"line_id": "L4"}, facts)), Allow
    )
    assert isinstance(
        check_resume_contract(
            _ctx("telecom", "resume_line", {"line_id": "L4"}, facts, policy_time=None)
        ),
        Allow,
    )
    assert isinstance(
        check_resume_contract(_ctx("telecom", "resume_line", {"line_id": "L9"}, facts)),
        NeedEvidence,
    )
    assert isinstance(
        check_refuel_max(_ctx("telecom", "refuel_data", {"gb_amount": "2"}, facts)), Allow
    )
    assert isinstance(
        check_refuel_max(_ctx("telecom", "refuel_data", {"gb_amount": 2.5}, facts)), Block
    )
    assert isinstance(
        check_refuel_max(_ctx("telecom", "refuel_data", {"gb_amount": "x"}, facts)), Allow
    )
    assert isinstance(check_refuel_max(_ctx("telecom", "refuel_data", {}, facts)), Allow)


def test_guard_engine_rule_help_and_base_helpers() -> None:
    """FR-G6: base rule helpers and engine lookups behave for unknown tools and rules."""
    config = DomainConfig(
        domain="mock",
        tools={
            "w": ToolConfig(kind=ToolKind.WRITE, approval="never"),
            "r": ToolConfig(kind=ToolKind.READ),
        },
    )
    engine = GuardEngine(domain="mock", domain_config=config, limits=LimitsConfig())
    assert engine.mode_of(AIRLINE_RULES[0]) in ("enforce", "monitor", "off")
    assert engine._kinds["w"] is ToolKind.WRITE
    assert isinstance(allow(), Allow)
    assert block("r", "n").rule_id == ""
    assert need(ev("get_user", user_id="u1")).calls[0].tool == "get_user"


def test_limits_config_custom_values() -> None:
    """FR-G11: custom LimitsConfig values are accepted and exposed."""
    limits = LimitsConfig(llm_calls_per_session=7, usd_per_session=3.5, minutes_per_session=2)
    assert (limits.llm_calls_per_session, limits.usd_per_session, limits.minutes_per_session) == (
        7,
        3.5,
        2,
    )


def test_fact_store_direct_unknown_domain_and_error_passthrough() -> None:
    """FR-G3: unknown domains leave facts empty; error results are ignored."""
    history = [
        assistant_tool_item(call_id="c1", tool="get_user_details", arguments={}),
        ToolResultItem(
            call_id="c1",
            tool="get_user_details",
            content=json.dumps({"user_id": "U1"}),
            is_error=True,
        ),
        assistant_tool_item(call_id="c2", tool="get_user_details", arguments={}),
        ToolResultItem(
            call_id="c2",
            tool="get_user_details",
            content=json.dumps({"user_id": "U1"}),
        ),
    ]
    unknown = build_fact_store(history, "other")
    assert unknown.facts == {}
    assert unknown.tool_texts and len(unknown.tool_texts) == 2
    direct = FactStore(domain="airline")
    direct._apply_result("get_user_details", {}, json.dumps({"user_id": "U1"}), True)
    assert direct.facts == {}
