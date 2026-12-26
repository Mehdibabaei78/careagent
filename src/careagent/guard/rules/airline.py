"""Airline guardrail rules (Appendix B.1, AIR-*)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from careagent.core.models import GuardVerdict, NeedEvidence
from careagent.guard.rules.base import (
    BASE_CONFIRM_AIRLINE,
    RuleContext,
    RuleSpec,
    _need_verdict,
    allow,
    block,
    ev,
    need,
)

ALL_AIRLINE_WRITES = (
    "book_reservation",
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "send_certificate",
)

FREE_BAGS: dict[str, dict[str, int]] = {
    "regular": {"basic_economy": 0, "economy": 1, "business": 2},
    "silver": {"basic_economy": 1, "economy": 2, "business": 3},
    "gold": {"basic_economy": 2, "economy": 3, "business": 4},
}

FLOWN_STATUSES = frozenset({"flying", "landed"})


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", ""))
    except ValueError:
        return None
    return parsed.replace(tzinfo=None)


def _reservation(
    ctx: RuleContext, reservation_id: str
) -> tuple[dict[str, Any] | None, NeedEvidence | None]:
    res = ctx.facts.reservation(reservation_id)
    if res is None:
        return None, need(ev("get_reservation_details", reservation_id=reservation_id))
    return res, None


def _segments(res: dict[str, Any]) -> list[dict[str, Any]]:
    raw = res.get("flights")
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _statuses(ctx: RuleContext, res: dict[str, Any]) -> tuple[dict[str, str], NeedEvidence | None]:
    """Fetch flight statuses for every segment; ask for the missing ones."""
    statuses: dict[str, str] = {}
    missing = []
    for seg in _segments(res):
        number, date = seg.get("flight_number"), seg.get("date")
        if not isinstance(number, str) or not isinstance(date, str):
            continue
        found = ctx.facts.flight_status(number, date)
        if found is None:
            missing.append(ev("get_flight_status", flight_number=number, date=date))
        else:
            statuses[f"{number}|{date}"] = found
    if missing:
        return statuses, need(*missing)
    return statuses, None


def _user(ctx: RuleContext, user_id: str) -> tuple[dict[str, Any] | None, NeedEvidence | None]:
    user = ctx.facts.user(user_id)
    if user is None:
        return None, need(ev("get_user_details", user_id=user_id))
    return user, None


def check_identified(ctx: RuleContext) -> GuardVerdict:
    user_id = ctx.arguments.get("user_id")
    if isinstance(user_id, str) and user_id:
        if not ctx.facts.customer_stated(user_id):
            return block(
                reason=f"user_id {user_id!r} was never stated by the customer",
                next_step="Ask the customer for their user id and wait for their reply.",
            )
        return allow()
    reservation_id = ctx.arguments.get("reservation_id")
    if not isinstance(reservation_id, str):
        return allow()
    res, pending = _reservation(ctx, reservation_id)
    if res is None:
        return _need_verdict(pending)
    owner = res.get("user_id")
    if not isinstance(owner, str) or not owner:
        return allow()
    if not ctx.facts.customer_stated(owner):
        return block(
            reason=f"the reservation owner {owner!r} was never stated by the customer",
            next_step="Ask the customer to state their user id and wait for their reply.",
        )
    return allow()


def check_cancel_flown(ctx: RuleContext) -> GuardVerdict:
    reservation_id = ctx.arguments.get("reservation_id")
    if not isinstance(reservation_id, str):
        return allow()
    res, pending = _reservation(ctx, reservation_id)
    if res is None:
        return _need_verdict(pending)
    statuses, pending = _statuses(ctx, res)
    if pending is not None:
        return _need_verdict(pending)
    flown = sorted(key for key, status in statuses.items() if status in FLOWN_STATUSES)
    if flown:
        return block(
            reason=f"segments already flying or landed: {', '.join(flown)}",
            next_step="Explain that flown segments cannot be cancelled under the policy.",
        )
    return allow()


def check_cancel_eligible(ctx: RuleContext) -> GuardVerdict:
    reservation_id = ctx.arguments.get("reservation_id")
    if not isinstance(reservation_id, str):
        return allow()
    res, pending = _reservation(ctx, reservation_id)
    if res is None:
        return _need_verdict(pending)
    statuses, pending = _statuses(ctx, res)
    if pending is not None:
        return _need_verdict(pending)
    created = _parse_ts(res.get("created_at"))
    policy_time = ctx.policy_time
    recent = (
        created is not None
        and policy_time is not None
        and 0 <= (policy_time - created).total_seconds() <= 24 * 3600
    )
    cancelled = any(status == "cancelled" for status in statuses.values())
    business = res.get("cabin") == "business"
    insured = res.get("insurance") == "yes"
    if recent or cancelled or business or insured:
        return allow()
    return block(
        reason=(
            "reservation is not eligible for cancellation: created more than 24 h before "
            "policy time, no cancelled segment, cabin is not business and no insurance"
        ),
        next_step=(
            "Tell the customer that the reservation does not meet any cancellation condition, "
            "so it cannot be cancelled."
        ),
    )


def check_basic_economy(ctx: RuleContext) -> GuardVerdict:
    reservation_id = ctx.arguments.get("reservation_id")
    if not isinstance(reservation_id, str):
        return allow()
    res, pending = _reservation(ctx, reservation_id)
    if res is None:
        return _need_verdict(pending)
    if res.get("cabin") != "basic_economy":
        return allow()
    raw = ctx.arguments.get("flights")
    if not isinstance(raw, list):
        return allow()
    new_set = {
        (str(item.get("flight_number")), str(item.get("date")))
        for item in raw
        if isinstance(item, dict)
    }
    old_set = {(str(seg.get("flight_number")), str(seg.get("date"))) for seg in _segments(res)}
    if new_set != old_set:
        return block(
            reason="a basic economy reservation cannot change its flights",
            next_step="Explain that basic economy flights cannot be changed under the policy.",
        )
    return allow()


def check_cabin_flown(ctx: RuleContext) -> GuardVerdict:
    reservation_id = ctx.arguments.get("reservation_id")
    if not isinstance(reservation_id, str):
        return allow()
    res, pending = _reservation(ctx, reservation_id)
    if res is None:
        return _need_verdict(pending)
    cabin = ctx.arguments.get("cabin")
    if cabin == res.get("cabin"):
        return allow()
    statuses, pending = _statuses(ctx, res)
    if pending is not None:
        return _need_verdict(pending)
    flown = sorted(key for key, status in statuses.items() if status in FLOWN_STATUSES)
    if flown:
        return block(
            reason=f"cabin change requested but segments already flew: {', '.join(flown)}",
            next_step="Explain that the cabin cannot change after a segment has flown.",
        )
    return allow()


def check_route(ctx: RuleContext) -> GuardVerdict:
    reservation_id = ctx.arguments.get("reservation_id")
    raw = ctx.arguments.get("flights")
    if not isinstance(reservation_id, str) or not isinstance(raw, list) or not raw:
        return allow()
    res, pending = _reservation(ctx, reservation_id)
    if res is None:
        return _need_verdict(pending)
    first, last = raw[0], raw[-1]
    first_number = first.get("flight_number") if isinstance(first, dict) else None
    last_number = last.get("flight_number") if isinstance(last, dict) else None
    first_flight = ctx.facts.flight(first_number) if isinstance(first_number, str) else None
    last_flight = ctx.facts.flight(last_number) if isinstance(last_number, str) else None
    if first_flight is None or last_flight is None:
        ctx.flag("AIR-ROUTE: flight endpoints unknown; allowing and flagging")
        return allow()
    if first_flight.get("origin") != res.get("origin"):
        return block(
            reason=(
                f"first segment origin {first_flight.get('origin')!r} differs from "
                f"reservation origin {res.get('origin')!r}"
            ),
            next_step="Explain that the origin and final destination of the trip cannot change.",
        )
    expected_final = (
        res.get("origin") if res.get("flight_type") == "round_trip" else res.get("destination")
    )
    if last_flight.get("destination") != expected_final:
        return block(
            reason=(
                f"final destination {last_flight.get('destination')!r} differs from "
                f"required {expected_final!r}"
            ),
            next_step="Explain that the origin and final destination of the trip cannot change.",
        )
    return allow()


def check_bag_decrease(ctx: RuleContext) -> GuardVerdict:
    reservation_id = ctx.arguments.get("reservation_id")
    if not isinstance(reservation_id, str):
        return allow()
    res, pending = _reservation(ctx, reservation_id)
    if res is None:
        return _need_verdict(pending)
    new_total = ctx.arguments.get("total_baggages")
    current = res.get("total_baggages")
    if isinstance(new_total, int) and isinstance(current, int) and new_total < current:
        return block(
            reason=f"new total baggages {new_total} is below the current total {current}",
            next_step="Explain that the number of bags cannot be reduced.",
        )
    return allow()


def check_bag_fee(ctx: RuleContext) -> GuardVerdict:
    if ctx.tool == "update_reservation_baggages":
        reservation_id = ctx.arguments.get("reservation_id")
        if not isinstance(reservation_id, str):
            return allow()
        res, pending = _reservation(ctx, reservation_id)
        if res is None:
            return _need_verdict(pending)
        user_id = res.get("user_id")
        passengers_raw = res.get("passengers")
        cabin = res.get("cabin")
    else:
        user_id = ctx.arguments.get("user_id")
        passengers_raw = ctx.arguments.get("passengers")
        cabin = ctx.arguments.get("cabin")
    if not isinstance(user_id, str) or not isinstance(cabin, str):
        return allow()
    passengers = len(passengers_raw) if isinstance(passengers_raw, list) else 0
    total = ctx.arguments.get("total_baggages")
    nonfree = ctx.arguments.get("nonfree_baggages")
    user, pending = _user(ctx, user_id)
    if user is None:
        return _need_verdict(pending)
    membership = user.get("membership")
    table = FREE_BAGS.get(str(membership), {}).get(cabin)
    if table is None or not isinstance(total, int) or not isinstance(nonfree, int):
        return allow()
    expected = max(0, total - table * passengers)
    if nonfree != expected:
        return block(
            reason=(
                f"nonfree_baggages {nonfree} does not equal max(0, {total} - "
                f"{table} x {passengers}) = {expected}"
            ),
            next_step=(
                f"Set nonfree_baggages to {expected}; the customer's {membership} membership "
                f"gives {table} free bags per passenger in {cabin}."
            ),
        )
    return allow()


def check_pax_max(ctx: RuleContext) -> GuardVerdict:
    passengers = ctx.arguments.get("passengers")
    if isinstance(passengers, list) and len(passengers) > 5:
        return block(
            reason=f"booking requested for {len(passengers)} passengers; the maximum is 5",
            next_step="Explain that a reservation can have at most 5 passengers.",
        )
    return allow()


def _payment_source(payment_id: str, user: dict[str, Any] | None) -> str:
    methods = user.get("payment_methods") if isinstance(user, dict) else None
    if isinstance(methods, dict):
        entry = methods.get(payment_id)
        if isinstance(entry, dict) and isinstance(entry.get("source"), str):
            return str(entry["source"])
    for prefix in ("credit_card", "gift_card", "certificate"):
        if payment_id.startswith(prefix):
            return prefix
    return ""


def check_pay_mix(ctx: RuleContext) -> GuardVerdict:
    raw = ctx.arguments.get("payment_methods")
    if not isinstance(raw, list):
        return allow()
    user_id = ctx.arguments.get("user_id")
    user = None
    if isinstance(user_id, str):
        user, pending = _user(ctx, user_id)
        if user is None:
            return _need_verdict(pending)
    counts = {"certificate": 0, "credit_card": 0, "gift_card": 0}
    for item in raw:
        if not isinstance(item, dict):
            continue
        payment_id = item.get("payment_id") or item.get("id")
        if not isinstance(payment_id, str):
            continue
        source = _payment_source(payment_id, user)
        if source in counts:
            counts[source] += 1
    if counts["certificate"] > 1 or counts["credit_card"] > 1 or counts["gift_card"] > 3:
        return block(
            reason=(
                "payment methods exceed the allowed mix: "
                f"{counts['certificate']} certificates, {counts['credit_card']} credit cards, "
                f"{counts['gift_card']} gift cards"
            ),
            next_step="Use at most one certificate, one credit card and three gift cards.",
        )
    return allow()


def _send_certificate_facts(
    ctx: RuleContext,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None, GuardVerdict | None]:
    user_id = ctx.arguments.get("user_id")
    if not isinstance(user_id, str):
        return None, None, allow()
    user, pending = _user(ctx, user_id)
    if user is None:
        return None, None, pending
    raw_reservations = user.get("reservations")
    ids = (
        [item for item in raw_reservations if isinstance(item, str)]
        if isinstance(raw_reservations, list)
        else []
    )
    reservations: list[dict[str, Any]] = []
    missing = []
    for reservation_id in ids:
        res = ctx.facts.reservation(reservation_id)
        if res is None:
            missing.append(ev("get_reservation_details", reservation_id=reservation_id))
        else:
            reservations.append(res)
    if missing:
        return user, None, need(*missing)
    return user, reservations, None


def check_comp_eligible(ctx: RuleContext) -> GuardVerdict:
    user, reservations, verdict = _send_certificate_facts(ctx)
    if verdict is not None:
        return verdict
    if user is None or reservations is None:
        return allow()
    if user.get("membership") != "regular":
        return allow()
    eligible = any(
        res.get("insurance") == "yes" or res.get("cabin") == "business" for res in reservations
    )
    if not eligible:
        return block(
            reason=(
                "certificate requested for a regular member with no insured or business reservation"
            ),
            next_step="Explain that goodwill certificates need a business or insured booking.",
        )
    return allow()


def check_comp_amount(ctx: RuleContext) -> GuardVerdict:
    user, reservations, verdict = _send_certificate_facts(ctx)
    if verdict is not None:
        return verdict
    if user is None or reservations is None:
        return allow()
    amount = ctx.arguments.get("amount")
    if not isinstance(amount, (int, float)) or isinstance(amount, bool):
        return allow()
    allowed: set[int] = set()
    for res in reservations:
        passengers = res.get("passengers")
        if isinstance(passengers, list) and passengers:
            allowed.add(50 * len(passengers))
            allowed.add(100 * len(passengers))
    if not allowed:
        allowed = {50, 100}
    if int(amount) not in allowed or amount != int(amount):
        listed = ", ".join(str(item) for item in sorted(allowed))
        return block(
            reason=f"certificate amount {amount} is not one of the allowed values: {listed}",
            next_step=f"Send $50 or $100 per passenger of one reservation (allowed: {listed}).",
        )
    return allow()


AIRLINE_RULES: list[RuleSpec] = [
    RuleSpec("AIR-IDENTIFIED", None, "identity", "enforce", check_identified),
    RuleSpec("AIR-CANCEL-FLOWN", ("cancel_reservation",), "domain", "enforce", check_cancel_flown),
    RuleSpec(
        "AIR-CANCEL-ELIGIBLE",
        ("cancel_reservation",),
        "domain",
        "enforce",
        check_cancel_eligible,
    ),
    RuleSpec(
        "AIR-BASIC-ECONOMY",
        ("update_reservation_flights",),
        "domain",
        "enforce",
        check_basic_economy,
    ),
    RuleSpec(
        "AIR-CABIN-FLOWN", ("update_reservation_flights",), "domain", "enforce", check_cabin_flown
    ),
    RuleSpec("AIR-ROUTE", ("update_reservation_flights",), "domain", "enforce", check_route),
    RuleSpec(
        "AIR-BAG-DECREASE",
        ("update_reservation_baggages",),
        "domain",
        "enforce",
        check_bag_decrease,
    ),
    RuleSpec(
        "AIR-BAG-FEE",
        ("update_reservation_baggages", "book_reservation"),
        "domain",
        "enforce",
        check_bag_fee,
    ),
    RuleSpec("AIR-PAX-MAX", ("book_reservation",), "domain", "enforce", check_pax_max),
    RuleSpec("AIR-PAY-MIX", ("book_reservation",), "domain", "enforce", check_pay_mix),
    RuleSpec("AIR-COMP-ELIGIBLE", ("send_certificate",), "domain", "enforce", check_comp_eligible),
    RuleSpec("AIR-COMP-AMOUNT", ("send_certificate",), "domain", "enforce", check_comp_amount),
    BASE_CONFIRM_AIRLINE,
]
