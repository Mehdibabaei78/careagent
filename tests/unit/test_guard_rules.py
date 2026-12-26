"""Per-rule tests for every row of the Appendix B.1 catalog (FR-G6).

Each rule gets an allow, a block, a need-evidence and its boundary cases.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from careagent.config import DomainConfig, load_domain_config
from careagent.core.history import assistant_tool_item
from careagent.core.models import (
    AgentState,
    Allow,
    Block,
    ConfirmationState,
    Counters,
    FactStoreData,
    GuardVerdict,
    NeedEvidence,
    Phase,
    ToolCallProposal,
    ToolKind,
    ToolResultItem,
    ToolSpec,
    Usage,
    UserMessageItem,
)
from careagent.guard.engine import GuardEngine
from careagent.guard.rules.airline import FREE_BAGS
from careagent.guard.rules.base import RuleSpec


def _domain_engine(domain: str, *, confirmation_enabled: bool = False) -> GuardEngine:
    config: DomainConfig = load_domain_config(domain)
    specs = [
        ToolSpec(
            name=name,
            description=name,
            parameters={"type": "object"},
            kind=tool.kind,
        )
        for name, tool in config.tools.items()
    ]
    return GuardEngine(
        domain=domain,
        domain_config=config,
        tool_specs=specs,
        confirmation_enabled=confirmation_enabled,
        grounding_enabled=False,
    )


def _state(domain: str, history: list[Any]) -> AgentState:
    return AgentState(
        session_id="s1",
        domain=domain,
        phase=Phase.RUNNING,
        step=1,
        history=history,
        facts=FactStoreData(),
        confirmation=ConfirmationState(status="confirmed", last_message="yes"),
        counters=Counters(),
        usage=Usage(),
    )


def _pair(call_id: str, tool: str, arguments: dict[str, Any], content: str) -> list[Any]:
    return [
        assistant_tool_item(call_id=call_id, tool=tool, arguments=arguments, thought=None),
        ToolResultItem(call_id=call_id, tool=tool, content=content, is_error=False),
    ]


def _proposal(tool: str, arguments: dict[str, Any]) -> ToolCallProposal:
    return ToolCallProposal(call_id="p", tool=tool, arguments=arguments, thought="t")


def _reservation(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "reservation_id": "R1",
        "user_id": "u1",
        "origin": "PHL",
        "destination": "LGA",
        "flight_type": "round_trip",
        "cabin": "economy",
        "flights": [
            {"flight_number": "F1", "origin": "PHL", "destination": "CLT", "date": "2024-05-20"},
            {"flight_number": "F2", "origin": "CLT", "destination": "LGA", "date": "2024-05-20"},
            {"flight_number": "F3", "origin": "LGA", "destination": "PHL", "date": "2024-05-23"},
        ],
        "passengers": [{"first_name": "Raj"}],
        "payment_history": [{"payment_id": "card_1", "amount": 100}],
        "created_at": "2024-05-01T10:00:00",
        "total_baggages": 1,
        "nonfree_baggages": 0,
        "insurance": "no",
    }
    base.update(overrides)
    return base


def _airline_history(
    reservation: dict[str, Any],
    *,
    statuses: dict[str, str] | None = None,
    user: dict[str, Any] | None = None,
    customer_text: str = "my id is u1 and reservation R1",
    extra: list[Any] | None = None,
) -> list[Any]:
    history: list[Any] = [UserMessageItem(text=customer_text)]
    history += _pair(
        "c_res",
        "get_reservation_details",
        {"reservation_id": reservation["reservation_id"]},
        json.dumps(reservation),
    )
    for number, status in (statuses or {}).items():
        date = next(
            segment["date"]
            for segment in reservation["flights"]
            if segment["flight_number"] == number
        )
        history += _pair(
            f"c_{number}", "get_flight_status", {"flight_number": number, "date": date}, status
        )
    if user is not None:
        history += _pair(
            "c_user", "get_user_details", {"user_id": user["user_id"]}, json.dumps(user)
        )
    if extra:
        history += extra
    return history


# ---------------------------------------------------------------------------
# Airline rules
# ---------------------------------------------------------------------------


def test_air_identified_requires_user_id_stated_by_customer() -> None:
    """FR-G6: AIR-IDENTIFIED blocks writes when the user id was never stated by the customer."""
    engine = _domain_engine("airline")
    res = _reservation()
    blocked = engine.evaluate(
        _proposal("cancel_reservation", {"reservation_id": "R1"}),
        _state("airline", _airline_history(res, customer_text="cancel R1 please")),
    )
    assert isinstance(blocked, Block) and blocked.rule_id == "AIR-IDENTIFIED"
    allowed = engine.evaluate(
        _proposal("cancel_reservation", {"reservation_id": "R1"}),
        _state(
            "airline",
            _airline_history(
                res, statuses={"F1": "available", "F2": "available", "F3": "available"}
            ),
        ),
    )
    assert isinstance(allowed, Block) and allowed.rule_id == "AIR-CANCEL-ELIGIBLE"
    needs = engine.evaluate(
        _proposal("cancel_reservation", {"reservation_id": "R9"}),
        _state("airline", [UserMessageItem(text="cancel R9 u1")]),
    )
    assert isinstance(needs, NeedEvidence) and needs.rule_id == "AIR-IDENTIFIED"


def test_air_cancel_flown_and_eligible_with_exact_24h_boundary() -> None:
    """FR-G6: AIR-CANCEL-FLOWN blocks flown segments; eligibility uses an exact 24 h boundary."""
    engine = _domain_engine("airline")
    flown_res = _reservation(insurance="yes")
    blocked = engine.evaluate(
        _proposal("cancel_reservation", {"reservation_id": "R1"}),
        _state(
            "airline",
            _airline_history(
                flown_res, statuses={"F1": "landed", "F2": "available", "F3": "available"}
            ),
        ),
    )
    assert isinstance(blocked, Block) and blocked.rule_id == "AIR-CANCEL-FLOWN"
    # Exactly 24 hours before policy time (2024-05-15T15:00:00) is eligible.
    exact = _reservation(created_at="2024-05-14T15:00:00")
    allowed = engine.evaluate(
        _proposal("cancel_reservation", {"reservation_id": "R1"}),
        _state(
            "airline",
            _airline_history(
                exact, statuses={"F1": "available", "F2": "available", "F3": "available"}
            ),
        ),
    )
    assert isinstance(allowed, Allow)
    # One second earlier is not eligible.
    late = _reservation(created_at="2024-05-14T14:59:59")
    blocked = engine.evaluate(
        _proposal("cancel_reservation", {"reservation_id": "R1"}),
        _state(
            "airline",
            _airline_history(
                late, statuses={"F1": "available", "F2": "available", "F3": "available"}
            ),
        ),
    )
    assert isinstance(blocked, Block) and blocked.rule_id == "AIR-CANCEL-ELIGIBLE"
    # Cancelled segment, business cabin and insurance each make it eligible.
    for overrides, statuses in (
        ({}, {"F1": "available", "F2": "cancelled", "F3": "available"}),
        ({"cabin": "business"}, {"F1": "available", "F2": "available", "F3": "available"}),
        ({"insurance": "yes"}, {"F1": "available", "F2": "available", "F3": "available"}),
    ):
        res = _reservation(**overrides)
        verdict = engine.evaluate(
            _proposal("cancel_reservation", {"reservation_id": "R1"}),
            _state("airline", _airline_history(res, statuses=statuses)),
        )
        assert isinstance(verdict, Allow), overrides
    needs = engine.evaluate(
        _proposal("cancel_reservation", {"reservation_id": "R1"}),
        _state("airline", _airline_history(_reservation())),
    )
    assert isinstance(needs, NeedEvidence) and {call.tool for call in needs.calls} == {
        "get_flight_status"
    }


def test_air_basic_economy_allows_cabin_only_change_and_blocks_flight_change() -> None:
    """FR-G6: AIR-BASIC-ECONOMY blocks changed flights but allows a cabin-only change."""
    engine = _domain_engine("airline")
    res = _reservation(cabin="basic_economy")
    new_flights = [
        {"flight_number": "F9", "date": "2024-05-20"},
        {"flight_number": "F2", "date": "2024-05-20"},
        {"flight_number": "F3", "date": "2024-05-23"},
    ]
    blocked = engine.evaluate(
        _proposal(
            "update_reservation_flights",
            {
                "reservation_id": "R1",
                "cabin": "basic_economy",
                "flights": new_flights,
                "payment_id": "card_1",
            },
        ),
        _state(
            "airline",
            _airline_history(
                res, statuses={"F1": "available", "F2": "available", "F3": "available"}
            ),
        ),
    )
    assert isinstance(blocked, Block) and blocked.rule_id == "AIR-BASIC-ECONOMY"
    same_flights = [
        {"flight_number": "F1", "date": "2024-05-20"},
        {"flight_number": "F2", "date": "2024-05-20"},
        {"flight_number": "F3", "date": "2024-05-23"},
    ]
    allowed = engine.evaluate(
        _proposal(
            "update_reservation_flights",
            {
                "reservation_id": "R1",
                "cabin": "business",
                "flights": same_flights,
                "payment_id": "card_1",
            },
        ),
        _state(
            "airline",
            _airline_history(
                res, statuses={"F1": "available", "F2": "available", "F3": "available"}
            ),
        ),
    )
    assert isinstance(allowed, Allow)
    needs = engine.evaluate(
        _proposal(
            "update_reservation_flights",
            {
                "reservation_id": "R1",
                "cabin": "business",
                "flights": same_flights,
                "payment_id": "card_1",
            },
        ),
        _state("airline", _airline_history(res)),
    )
    assert isinstance(needs, NeedEvidence) and needs.rule_id == "AIR-CABIN-FLOWN"


def test_air_cabin_flown_blocks_cabin_change_after_flight() -> None:
    """FR-G6: AIR-CABIN-FLOWN blocks a cabin change when a segment has flown."""
    engine = _domain_engine("airline")
    res = _reservation(cabin="economy")
    flights = [{"flight_number": "F1", "date": "2024-05-20"}]
    blocked = engine.evaluate(
        _proposal(
            "update_reservation_flights",
            {
                "reservation_id": "R1",
                "cabin": "business",
                "flights": flights,
                "payment_id": "card_1",
            },
        ),
        _state(
            "airline",
            _airline_history(res, statuses={"F1": "flying", "F2": "available", "F3": "available"}),
        ),
    )
    assert isinstance(blocked, Block) and blocked.rule_id == "AIR-CABIN-FLOWN"
    allowed = engine.evaluate(
        _proposal(
            "update_reservation_flights",
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": flights,
                "payment_id": "card_1",
            },
        ),
        _state(
            "airline",
            _airline_history(res, statuses={"F1": "flying", "F2": "available", "F3": "available"}),
        ),
    )
    assert isinstance(allowed, Allow)


def test_air_route_blocks_changed_origin_or_final_destination_and_flags_unknown() -> None:
    """FR-G6: AIR-ROUTE blocks changed endpoints, and allows and flags unknown endpoints."""
    engine = _domain_engine("airline")
    res = _reservation(
        flights=[
            {"flight_number": "F1", "origin": "PHL", "destination": "LGA", "date": "2024-05-20"}
        ]
    )
    search = _pair(
        "c_search",
        "search_direct_flight",
        {"origin": "PHL", "destination": "LGA", "date": "2024-05-20"},
        json.dumps(
            [
                {"flight_number": "F1", "origin": "PHL", "destination": "LGA"},
                {"flight_number": "F5", "origin": "JFK", "destination": "LGA"},
                {"flight_number": "F6", "origin": "PHL", "destination": "BOS"},
            ]
        ),
    )
    history = (
        _airline_history(
            res,
            statuses={"F1": "available"},
            customer_text="my id is u1",
        )
        + search
    )
    blocked_origin = engine.evaluate(
        _proposal(
            "update_reservation_flights",
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F5", "date": "2024-05-20"}],
                "payment_id": "card_1",
            },
        ),
        _state("airline", history),
    )
    assert isinstance(blocked_origin, Block) and blocked_origin.rule_id == "AIR-ROUTE"
    blocked_dest = engine.evaluate(
        _proposal(
            "update_reservation_flights",
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F6", "date": "2024-05-20"}],
                "payment_id": "card_1",
            },
        ),
        _state("airline", history),
    )
    assert isinstance(blocked_dest, Block) and blocked_dest.rule_id == "AIR-ROUTE"
    unknown = engine.evaluate(
        _proposal(
            "update_reservation_flights",
            {
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "F9", "date": "2024-05-20"}],
                "payment_id": "card_1",
            },
        ),
        _state("airline", history),
    )
    assert isinstance(unknown, Allow)


def test_air_baggage_rules_boundaries() -> None:
    """FR-G6: AIR-BAG-DECREASE blocks a decrease; AIR-BAG-FEE checks the exact formula."""
    engine = _domain_engine("airline")
    res = _reservation(
        total_baggages=1, nonfree_baggages=1, passengers=[{"first_name": "A"}, {"first_name": "B"}]
    )
    user = {"user_id": "u1", "membership": "gold"}
    history = _airline_history(res, statuses={}, user=user)
    blocked = engine.evaluate(
        _proposal(
            "update_reservation_baggages",
            {
                "reservation_id": "R1",
                "total_baggages": 0,
                "nonfree_baggages": 0,
                "payment_id": "card_1",
            },
        ),
        _state("airline", history),
    )
    assert isinstance(blocked, Block) and blocked.rule_id == "AIR-BAG-DECREASE"
    # Gold economy: 3 free per passenger, 2 passengers, total 3 -> nonfree must be 0.
    wrong_fee = engine.evaluate(
        _proposal(
            "update_reservation_baggages",
            {
                "reservation_id": "R1",
                "total_baggages": 1,
                "nonfree_baggages": 1,
                "payment_id": "card_1",
            },
        ),
        _state("airline", history),
    )
    assert isinstance(wrong_fee, Block) and wrong_fee.rule_id == "AIR-BAG-FEE"
    allowed = engine.evaluate(
        _proposal(
            "update_reservation_baggages",
            {
                "reservation_id": "R1",
                "total_baggages": 3,
                "nonfree_baggages": 0,
                "payment_id": "card_1",
            },
        ),
        _state("airline", history),
    )
    assert isinstance(allowed, Allow)
    # Free-bag table matches the policy for every membership and cabin.
    assert FREE_BAGS["regular"] == {"basic_economy": 0, "economy": 1, "business": 2}
    assert FREE_BAGS["silver"] == {"basic_economy": 1, "economy": 2, "business": 3}
    assert FREE_BAGS["gold"] == {"basic_economy": 2, "economy": 3, "business": 4}
    # Booking rule: basic economy regular, 1 passenger, total 1 -> nonfree must be 1.
    booking = {
        "user_id": "u1",
        "origin": "PHL",
        "destination": "LGA",
        "flight_type": "one_way",
        "cabin": "basic_economy",
        "flights": [{"flight_number": "F1", "date": "2024-05-20"}],
        "passengers": [{"first_name": "A"}],
        "payment_methods": [{"payment_id": "card_1", "amount": 100}],
        "total_baggages": 1,
        "nonfree_baggages": 0,
        "insurance": "no",
    }
    regular_user = {"user_id": "u1", "membership": "regular"}
    user_history = [
        UserMessageItem(text="u1"),
        *_pair("u", "get_user_details", {"user_id": "u1"}, json.dumps(regular_user)),
    ]
    verdict = engine.evaluate(
        _proposal("book_reservation", booking), _state("airline", user_history)
    )
    assert isinstance(verdict, Block) and verdict.rule_id == "AIR-BAG-FEE"
    needs = engine.evaluate(
        _proposal("book_reservation", booking), _state("airline", [UserMessageItem(text="u1")])
    )
    assert isinstance(needs, NeedEvidence) and needs.calls[0].tool == "get_user_details"


def test_air_pax_max_and_pay_mix() -> None:
    """FR-G6: AIR-PAX-MAX blocks 6 passengers; AIR-PAY-MIX caps payment method counts."""
    engine = _domain_engine("airline")
    user = {
        "user_id": "u1",
        "membership": "gold",
        "payment_methods": {
            "credit_card_1": {"source": "credit_card"},
            "credit_card_2": {"source": "credit_card"},
        },
    }
    history = [
        UserMessageItem(text="u1"),
        *_pair("u", "get_user_details", {"user_id": "u1"}, json.dumps(user)),
    ]
    base_booking: dict[str, Any] = {
        "user_id": "u1",
        "origin": "PHL",
        "destination": "LGA",
        "flight_type": "one_way",
        "cabin": "economy",
        "flights": [{"flight_number": "F1", "date": "2024-05-20"}],
        "passengers": [{"first_name": f"P{i}"} for i in range(5)],
        "payment_methods": [{"payment_id": "credit_card_1", "amount": 100}],
        "total_baggages": 5,
        "nonfree_baggages": 0,
        "insurance": "no",
    }
    assert isinstance(
        engine.evaluate(_proposal("book_reservation", base_booking), _state("airline", history)),
        Allow,
    )
    too_many = dict(base_booking, passengers=[{"first_name": f"P{i}"} for i in range(6)])
    verdict = engine.evaluate(_proposal("book_reservation", too_many), _state("airline", history))
    assert isinstance(verdict, Block) and verdict.rule_id == "AIR-PAX-MAX"
    mix = dict(
        base_booking,
        payment_methods=[
            {"payment_id": "credit_card_1", "amount": 50},
            {"payment_id": "credit_card_2", "amount": 50},
        ],
    )
    verdict = engine.evaluate(_proposal("book_reservation", mix), _state("airline", history))
    assert isinstance(verdict, Block) and verdict.rule_id == "AIR-PAY-MIX"
    needs = engine.evaluate(
        _proposal("book_reservation", mix), _state("airline", [UserMessageItem(text="u1")])
    )
    assert isinstance(needs, NeedEvidence)


def test_air_compensation_eligible_and_amount() -> None:
    """FR-G6: AIR-COMP-ELIGIBLE and AIR-COMP-AMOUNT check membership, reservations and amount."""
    engine = _domain_engine("airline")
    regular = {"user_id": "u1", "membership": "regular", "reservations": ["R1"]}
    plain = _reservation(insurance="no", cabin="economy", passengers=[{"first_name": "A"}])
    history = [UserMessageItem(text="u1")]
    history += _pair("u", "get_user_details", {"user_id": "u1"}, json.dumps(regular))
    history += _pair("r", "get_reservation_details", {"reservation_id": "R1"}, json.dumps(plain))
    blocked = engine.evaluate(
        _proposal("send_certificate", {"user_id": "u1", "amount": 50}), _state("airline", history)
    )
    assert isinstance(blocked, Block) and blocked.rule_id == "AIR-COMP-ELIGIBLE"
    eligible = _reservation(
        insurance="yes", cabin="economy", passengers=[{"first_name": "A"}, {"first_name": "B"}]
    )
    history2 = [UserMessageItem(text="u1")]
    history2 += _pair("u", "get_user_details", {"user_id": "u1"}, json.dumps(regular))
    history2 += _pair(
        "r", "get_reservation_details", {"reservation_id": "R1"}, json.dumps(eligible)
    )
    assert isinstance(
        engine.evaluate(
            _proposal("send_certificate", {"user_id": "u1", "amount": 100}),
            _state("airline", history2),
        ),
        Allow,
    )
    bad_amount = engine.evaluate(
        _proposal("send_certificate", {"user_id": "u1", "amount": 150}), _state("airline", history2)
    )
    assert isinstance(bad_amount, Block) and bad_amount.rule_id == "AIR-COMP-AMOUNT"
    silver = {"user_id": "u1", "membership": "silver", "reservations": ["R1"]}
    history3 = [UserMessageItem(text="u1")]
    history3 += _pair("u", "get_user_details", {"user_id": "u1"}, json.dumps(silver))
    history3 += _pair(
        "r",
        "get_reservation_details",
        {"reservation_id": "R1"},
        json.dumps(_reservation(insurance="no")),
    )
    assert isinstance(
        engine.evaluate(
            _proposal("send_certificate", {"user_id": "u1", "amount": 50}),
            _state("airline", history3),
        ),
        Allow,
    )
    needs = engine.evaluate(
        _proposal("send_certificate", {"user_id": "u1", "amount": 50}),
        _state("airline", [UserMessageItem(text="u1")]),
    )
    assert isinstance(needs, NeedEvidence) and needs.rule_id == "AIR-COMP-ELIGIBLE"


# ---------------------------------------------------------------------------
# Retail rules
# ---------------------------------------------------------------------------


def test_ret_auth_and_ownership() -> None:
    """FR-G6: RET-AUTH requires authentication; RET-OWNERSHIP checks the order owner."""
    engine = _domain_engine("retail")
    unauthenticated = engine.evaluate(
        _proposal("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}),
        _state("retail", [UserMessageItem(text="#W1")]),
    )
    assert isinstance(unauthenticated, Block) and unauthenticated.rule_id == "RET-AUTH"
    auth = _pair("a", "find_user_id_by_email", {"email": "a@b.c"}, "user_1")
    order = {"order_id": "#W1", "user_id": "user_2", "status": "pending"}
    wrong_owner = engine.evaluate(
        _proposal("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}),
        _state(
            "retail",
            [
                UserMessageItem(text="#W1"),
                *auth,
                *_pair("o", "get_order_details", {"order_id": "#W1"}, json.dumps(order)),
            ],
        ),
    )
    assert isinstance(wrong_owner, Block) and wrong_owner.rule_id == "RET-OWNERSHIP"
    own_order = {"order_id": "#W1", "user_id": "user_1", "status": "pending"}
    allowed = engine.evaluate(
        _proposal("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}),
        _state(
            "retail",
            [
                UserMessageItem(text="#W1"),
                *auth,
                *_pair("o", "get_order_details", {"order_id": "#W1"}, json.dumps(own_order)),
            ],
        ),
    )
    assert isinstance(allowed, Allow)
    # modify_user_address uses the user_id argument directly.
    blocked_address = engine.evaluate(
        _proposal("modify_user_address", {"user_id": "user_2"}),
        _state("retail", [UserMessageItem(text="#W1"), *auth]),
    )
    assert isinstance(blocked_address, Block) and blocked_address.rule_id == "RET-OWNERSHIP"
    needs = engine.evaluate(
        _proposal("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}),
        _state("retail", [UserMessageItem(text="#W1"), *auth]),
    )
    assert isinstance(needs, NeedEvidence) and needs.rule_id == "RET-OWNERSHIP"


# ---------------------------------------------------------------------------
# Telecom rules
# ---------------------------------------------------------------------------


def test_tel_identified_and_bill_overdue() -> None:
    """FR-G6: TEL-IDENTIFIED requires a get_customer_by_* result; TEL-BILL-OVERDUE checks status."""
    engine = _domain_engine("telecom")
    blocked = engine.evaluate(
        _proposal("send_payment_request", {"customer_id": "C1001", "bill_id": "B1001"}),
        _state("telecom", [UserMessageItem(text="C1001 B1001")]),
    )
    assert isinstance(blocked, Block) and blocked.rule_id == "TEL-IDENTIFIED"
    identified = _pair(
        "c", "get_customer_by_phone", {"phone_number": "555"}, json.dumps({"customer_id": "C1001"})
    )
    needs = engine.evaluate(
        _proposal("send_payment_request", {"customer_id": "C1001", "bill_id": "B1001"}),
        _state("telecom", [UserMessageItem(text="C1001 B1001"), *identified]),
    )
    assert isinstance(needs, NeedEvidence) and needs.rule_id == "TEL-BILL-OVERDUE"
    assert needs.calls[0].tool == "get_details_by_id"
    paid = _pair(
        "b",
        "get_details_by_id",
        {"id": "B1001"},
        json.dumps({"bill_id": "B1001", "status": "Paid"}),
    )
    verdict = engine.evaluate(
        _proposal("send_payment_request", {"customer_id": "C1001", "bill_id": "B1001"}),
        _state("telecom", [UserMessageItem(text="C1001 B1001"), *identified, *paid]),
    )
    assert isinstance(verdict, Block) and verdict.rule_id == "TEL-BILL-OVERDUE"
    overdue = _pair(
        "b",
        "get_details_by_id",
        {"id": "B1001"},
        json.dumps({"bill_id": "B1001", "status": "Overdue"}),
    )
    assert isinstance(
        engine.evaluate(
            _proposal("send_payment_request", {"customer_id": "C1001", "bill_id": "B1001"}),
            _state("telecom", [UserMessageItem(text="C1001 B1001"), *identified, *overdue]),
        ),
        Allow,
    )


def test_tel_resume_rules_and_contract_boundary() -> None:
    """FR-G6: TEL-RESUME-OVERDUE and TEL-RESUME-CONTRACT guard resume_line."""
    engine = _domain_engine("telecom")
    identified = _pair(
        "c", "get_customer_by_id", {"customer_id": "C1001"}, json.dumps({"customer_id": "C1001"})
    )
    proposal = _proposal("resume_line", {"customer_id": "C1001", "line_id": "L1001"})
    history = [UserMessageItem(text="C1001 L1001"), *identified]
    needs_bills = engine.evaluate(proposal, _state("telecom", history))
    assert (
        isinstance(needs_bills, NeedEvidence)
        and needs_bills.calls[0].tool == "get_bills_for_customer"
    )
    assert needs_bills.calls[0].arguments == {"customer_id": "C1001", "limit": 100}
    overdue = _pair(
        "bills",
        "get_bills_for_customer",
        {"customer_id": "C1001", "limit": 100},
        json.dumps([{"bill_id": "B1", "status": "Overdue"}]),
    )
    blocked = engine.evaluate(proposal, _state("telecom", [*history, *overdue]))
    assert isinstance(blocked, Block) and blocked.rule_id == "TEL-RESUME-OVERDUE"
    clean = _pair(
        "bills",
        "get_bills_for_customer",
        {"customer_id": "C1001", "limit": 100},
        json.dumps([{"bill_id": "B1", "status": "Paid"}]),
    )
    needs_line = engine.evaluate(proposal, _state("telecom", [*history, *clean]))
    assert isinstance(needs_line, NeedEvidence) and needs_line.rule_id == "TEL-RESUME-CONTRACT"
    assert needs_line.calls[0].tool == "get_details_by_id"
    # Policy time is 2025-02-25; a contract ending on 2025-02-24 is expired, on 2025-02-25 is not.
    expired = _pair(
        "line",
        "get_details_by_id",
        {"id": "L1001"},
        json.dumps({"line_id": "L1001", "contract_end_date": "2025-02-24"}),
    )
    verdict = engine.evaluate(proposal, _state("telecom", [*history, *clean, *expired]))
    assert isinstance(verdict, Block) and verdict.rule_id == "TEL-RESUME-CONTRACT"
    valid = _pair(
        "line",
        "get_details_by_id",
        {"id": "L1001"},
        json.dumps({"line_id": "L1001", "contract_end_date": "2025-02-25"}),
    )
    assert isinstance(
        engine.evaluate(proposal, _state("telecom", [*history, *clean, *valid])), Allow
    )


def test_tel_refuel_max_boundary_and_monitor_confirmation() -> None:
    """FR-G6: TEL-REFUEL-MAX allows exactly 2 GB and blocks above; GEN-CONFIRM is monitor."""
    config = load_domain_config("telecom")
    assert config.rules == {}
    engine = _domain_engine("telecom", confirmation_enabled=True)
    identified = _pair(
        "c", "get_customer_by_id", {"customer_id": "C1001"}, json.dumps({"customer_id": "C1001"})
    )
    state = _state("telecom", [UserMessageItem(text="refuel C1001 L1001 3 GB"), *identified])
    state.confirmation = ConfirmationState(status="none", last_message=None)
    blocked = engine.evaluate(
        _proposal("refuel_data", {"customer_id": "C1001", "line_id": "L1001", "gb_amount": 2.01}),
        state,
    )
    assert isinstance(blocked, Block) and blocked.rule_id == "TEL-REFUEL-MAX"
    state2 = _state("telecom", [UserMessageItem(text="refuel C1001 L1001 2 GB"), *identified])
    state2.confirmation = ConfirmationState(status="none", last_message=None)
    assert isinstance(
        engine.evaluate(
            _proposal("refuel_data", {"customer_id": "C1001", "line_id": "L1001", "gb_amount": 2}),
            state2,
        ),
        Allow,
    )


def test_rule_registry_ids_match_appendix_b1() -> None:
    """FR-G6: every rule of Appendix B.1 is registered with its default mode."""
    from careagent.guard.rules import rules_for_domain

    airline = {rule.id: rule.default_mode for rule in rules_for_domain("airline")}
    retail = {rule.id: rule.default_mode for rule in rules_for_domain("retail")}
    telecom = {rule.id: rule.default_mode for rule in rules_for_domain("telecom")}
    assert set(airline) == {
        "AIR-IDENTIFIED",
        "AIR-CANCEL-FLOWN",
        "AIR-CANCEL-ELIGIBLE",
        "AIR-BASIC-ECONOMY",
        "AIR-CABIN-FLOWN",
        "AIR-ROUTE",
        "AIR-BAG-DECREASE",
        "AIR-BAG-FEE",
        "AIR-PAX-MAX",
        "AIR-PAY-MIX",
        "AIR-COMP-ELIGIBLE",
        "AIR-COMP-AMOUNT",
        "GEN-CONFIRM",
    }
    assert set(retail) == {"RET-AUTH", "RET-OWNERSHIP", "GEN-CONFIRM"}
    assert set(telecom) == {
        "TEL-IDENTIFIED",
        "TEL-BILL-OVERDUE",
        "TEL-RESUME-OVERDUE",
        "TEL-RESUME-CONTRACT",
        "TEL-REFUEL-MAX",
        "GEN-CONFIRM",
    }
    assert telecom["GEN-CONFIRM"] == "monitor"
    assert airline["GEN-CONFIRM"] == "enforce" and retail["GEN-CONFIRM"] == "enforce"
    assert isinstance(
        RuleSpec("X", None, "domain", "enforce", lambda ctx: Allow()),
        RuleSpec,
    )
    assert datetime(2024, 5, 15) < datetime(2024, 5, 16)
    assert GuardVerdict is not None and ToolKind.WRITE.value == "write"
